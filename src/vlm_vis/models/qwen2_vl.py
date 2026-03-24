from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


ImageLike = Image.Image | str | Path


@dataclass(frozen=True)
class GenerationResult:
    prompt_text: str
    generated_text: str
    generated_token_ids: list[int]


@dataclass(frozen=True)
class CandidateScore:
    answer: str
    total_logprob: float
    avg_logprob: float
    token_count: int
    prompt_token_count: int


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


def _coerce_image(image: ImageLike | None) -> Image.Image | None:
    if image is None:
        return None

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    path = Path(image)
    with Image.open(path) as img:
        return img.convert("RGB")


class Qwen2VLInterface:
    """
    Thin, tracing-friendly wrapper around Qwen2-VL.

    Design goals:
    - single-image QA first
    - clean prompt construction
    - no dependency on qwen_vl_utils
    - easy access to model/processor for later hooks and tracing
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | str = "auto",
        device_map: str | dict[str, Any] | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        attn_implementation: str | None = None,
        local_files_only: bool = False,
        use_fast: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)

        processor_kwargs: dict[str, Any] = {}
        if min_pixels is not None:
            processor_kwargs["min_pixels"] = min_pixels
        if max_pixels is not None:
            processor_kwargs["max_pixels"] = max_pixels

        self.processor = AutoProcessor.from_pretrained(
            model_name,
            use_fast=use_fast,
            local_files_only=local_files_only,
            **processor_kwargs,
        )

        model_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "local_files_only": local_files_only,
        }
        if device_map is not None:
            model_kwargs["device_map"] = device_map
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            **model_kwargs,
        )

        # For hook-based work, a single device is simpler than device_map="auto".
        if device_map is None:
            self.model.to(self.device)

        self.model.eval()
        self.tokenizer = self.processor.tokenizer

    @staticmethod
    def build_messages(
        question: str,
        *,
        has_image: bool = True,
        system_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []

        if system_prompt is not None:
            messages.append(
                {
                    "role": "system",
                    "content": system_prompt,
                }
            )

        if has_image:
            user_content: list[dict[str, Any]] = [
                {"type": "image"},
                {"type": "text", "text": question},
            ]
            messages.append(
                {
                    "role": "user",
                    "content": user_content,
                }
            )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": question,
                }
            )

        return messages

    def build_prompt_text(
        self,
        question: str,
        *,
        has_image: bool = True,
        system_prompt: str | None = None,
        add_generation_prompt: bool = True,
    ) -> str:
        messages = self.build_messages(
            question=question,
            has_image=has_image,
            system_prompt=system_prompt,
        )
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        return prompt_text

    def prepare_inputs_from_prompt(
        self,
        prompt_text: str,
        *,
        image: ImageLike | None = None,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        pil_image = _coerce_image(image)

        processor_kwargs: dict[str, Any] = {
            "text": [prompt_text],
            "padding": padding,
            "return_tensors": return_tensors,
        }
        if pil_image is not None:
            processor_kwargs["images"] = [pil_image]

        inputs = self.processor(**processor_kwargs)
        return _move_batch_to_device(dict(inputs), self.device)

    def prepare_qa_inputs(
        self,
        image: ImageLike | None,
        question: str,
        *,
        system_prompt: str | None = None,
        add_generation_prompt: bool = True,
        padding: bool = True,
        return_tensors: str = "pt",
    ) -> tuple[dict[str, Any], str]:
        prompt_text = self.build_prompt_text(
            question=question,
            has_image=image is not None,
            system_prompt=system_prompt,
            add_generation_prompt=add_generation_prompt,
        )
        inputs = self.prepare_inputs_from_prompt(
            prompt_text,
            image=image,
            padding=padding,
            return_tensors=return_tensors,
        )
        return inputs, prompt_text

    @torch.inference_mode()
    def forward(
        self,
        image: ImageLike | None,
        question: str,
        *,
        system_prompt: str | None = None,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        use_cache: bool = False,
        add_generation_prompt: bool = True,
        **model_kwargs: Any,
    ) -> tuple[Any, dict[str, Any], str]:
        inputs, prompt_text = self.prepare_qa_inputs(
            image=image,
            question=question,
            system_prompt=system_prompt,
            add_generation_prompt=add_generation_prompt,
        )
        outputs = self.model(
            **inputs,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            use_cache=use_cache,
            return_dict=True,
            **model_kwargs,
        )
        return outputs, inputs, prompt_text

    @torch.inference_mode()
    def generate(
        self,
        image: ImageLike | None,
        question: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = 32,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        clean_up_tokenization_spaces: bool = False,
        **generate_kwargs: Any,
    ) -> GenerationResult:
        inputs, prompt_text = self.prepare_qa_inputs(
            image=image,
            question=question,
            system_prompt=system_prompt,
            add_generation_prompt=True,
        )

        effective_generate_kwargs = dict(generate_kwargs)
        effective_generate_kwargs["max_new_tokens"] = max_new_tokens
        effective_generate_kwargs["do_sample"] = do_sample

        if do_sample:
            effective_generate_kwargs["temperature"] = temperature
            effective_generate_kwargs["top_p"] = top_p

        output_ids = self.model.generate(
            **inputs,
            **effective_generate_kwargs,
        )

        generated_only = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], output_ids)
        ]
        generated_text = self.processor.batch_decode(
            generated_only,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
        )[0]

        return GenerationResult(
            prompt_text=prompt_text,
            generated_text=generated_text,
            generated_token_ids=generated_only[0].tolist(),
        )

    @torch.inference_mode()
    def score_answer(
        self,
        image: ImageLike | None,
        question: str,
        answer: str,
        *,
        system_prompt: str | None = None,
    ) -> CandidateScore:
        answer = answer.strip()

        prompt_inputs, prompt_text = self.prepare_qa_inputs(
            image=image,
            question=question,
            system_prompt=system_prompt,
            add_generation_prompt=True,
        )
        prompt_len = prompt_inputs["input_ids"].shape[1]

        full_text = prompt_text + answer
        full_inputs = self.prepare_inputs_from_prompt(
            full_text,
            image=image,
        )

        outputs = self.model(
            **full_inputs,
            return_dict=True,
            use_cache=False,
        )

        input_ids = full_inputs["input_ids"]                      # [1, L]
        logits = outputs.logits[:, :-1, :]                       # [1, L-1, V]
        target_ids = input_ids[:, 1:]                            # [1, L-1]

        answer_start_idx = prompt_len - 1
        if answer_start_idx >= target_ids.shape[1]:
            raise ValueError(
                f"No answer tokens found for answer={answer!r}. "
                f"prompt_len={prompt_len}, full_len={input_ids.shape[1]}"
            )

        answer_logits = logits[:, answer_start_idx:, :].float()
        answer_target_ids = target_ids[:, answer_start_idx:]

        log_probs = F.log_softmax(answer_logits, dim=-1)
        token_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=answer_target_ids.unsqueeze(-1),
        ).squeeze(-1)

        total_logprob = float(token_log_probs.sum().item())
        avg_logprob = float(token_log_probs.mean().item())
        token_count = int(answer_target_ids.shape[1])

        return CandidateScore(
            answer=answer,
            total_logprob=total_logprob,
            avg_logprob=avg_logprob,
            token_count=token_count,
            prompt_token_count=int(prompt_len),
        )

    @torch.inference_mode()
    def score_answer_options(
        self,
        image: ImageLike | None,
        question: str,
        answer_options: Sequence[str],
        *,
        system_prompt: str | None = None,
        length_normalize: bool = True,
        sort_descending: bool = True,
    ) -> list[CandidateScore]:
        scores = [
            self.score_answer(
                image=image,
                question=question,
                answer=answer,
                system_prompt=system_prompt,
            )
            for answer in answer_options
        ]

        if sort_descending:
            key_fn = (lambda x: x.avg_logprob) if length_normalize else (lambda x: x.total_logprob)
            scores = sorted(scores, key=key_fn, reverse=True)

        return scores

    def predict_best_answer(
        self,
        image: ImageLike | None,
        question: str,
        answer_options: Sequence[str],
        *,
        system_prompt: str | None = None,
        length_normalize: bool = True,
    ) -> CandidateScore:
        scores = self.score_answer_options(
            image=image,
            question=question,
            answer_options=answer_options,
            system_prompt=system_prompt,
            length_normalize=length_normalize,
            sort_descending=True,
        )
        return scores[0]

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        return self.processor.decode(
            token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )