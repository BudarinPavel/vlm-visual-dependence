from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from tqdm.auto import tqdm

from src.vlm_vis.models import CandidateScore, Qwen2VLInterface
from .metrics import (
    AnswerPreference,
    TraceComparison,
    build_trace_comparison,
    preference_from_candidate_scores,
)
from .patch import (
    ModulePatchSpec,
    collect_module_outputs,
    make_single_token_patch_spec,
    make_token_window_patch_spec,
    run_with_output_patching,
)


@dataclass(frozen=True)
class PreparedAnswerScoringInput:
    answer: str
    prompt_text: str
    prompt_len: int
    full_inputs: dict[str, Any]


@dataclass(frozen=True)
class PreparedTraceCase:
    question: str
    correct_answer: str
    incorrect_answer: str

    clean_correct: PreparedAnswerScoringInput
    clean_incorrect: PreparedAnswerScoringInput
    corrupt_correct: PreparedAnswerScoringInput
    corrupt_incorrect: PreparedAnswerScoringInput

    @property
    def prompt_token_count(self) -> int:
        return self.clean_correct.prompt_len

    @property
    def full_token_count(self) -> int:
        return int(self.clean_correct.full_inputs["input_ids"].shape[1])


@dataclass(frozen=True)
class TraceTokenResult:
    module_name: str
    token_index: int
    clean_preference: AnswerPreference
    corrupt_preference: AnswerPreference
    restored_preference: AnswerPreference
    comparison: TraceComparison


def _score_prepared_answer_from_outputs(
    *,
    answer: str,
    prompt_len: int,
    full_inputs: dict[str, Any],
    outputs: Any,
) -> CandidateScore:
    """
    Compute candidate answer score from a teacher-forced forward pass.

    We assume:
    - prompt_text already contains the generation prompt
    - full_inputs corresponds to prompt_text + answer
    """
    input_ids = full_inputs["input_ids"]               # [1, L]
    logits = outputs.logits[:, :-1, :]                # [1, L-1, V]
    target_ids = input_ids[:, 1:]                     # [1, L-1]

    answer_start_idx = prompt_len - 1
    if answer_start_idx >= target_ids.shape[1]:
        raise ValueError(
            f"No answer tokens found for answer={answer!r}. "
            f"prompt_len={prompt_len}, full_len={input_ids.shape[1]}"
        )

    answer_logits = logits[:, answer_start_idx:, :].float()
    answer_target_ids = target_ids[:, answer_start_idx:]

    log_probs = torch.nn.functional.log_softmax(answer_logits, dim=-1)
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
def prepare_answer_scoring_input(
    model_interface: Qwen2VLInterface,
    *,
    image: Any,
    question: str,
    answer: str,
    system_prompt: str | None = None,
) -> PreparedAnswerScoringInput:
    answer = answer.strip()

    prompt_inputs, prompt_text = model_interface.prepare_qa_inputs(
        image=image,
        question=question,
        system_prompt=system_prompt,
        add_generation_prompt=True,
    )
    prompt_len = int(prompt_inputs["input_ids"].shape[1])

    full_text = prompt_text + answer
    full_inputs = model_interface.prepare_inputs_from_prompt(
        full_text,
        image=image,
    )

    return PreparedAnswerScoringInput(
        answer=answer,
        prompt_text=prompt_text,
        prompt_len=prompt_len,
        full_inputs=full_inputs,
    )


@torch.inference_mode()
def prepare_trace_case(
    model_interface: Qwen2VLInterface,
    *,
    clean_image: Any,
    corrupt_image: Any,
    question: str,
    correct_answer: str,
    incorrect_answer: str,
    system_prompt: str | None = None,
) -> PreparedTraceCase:
    return PreparedTraceCase(
        question=question,
        correct_answer=correct_answer,
        incorrect_answer=incorrect_answer,
        clean_correct=prepare_answer_scoring_input(
            model_interface,
            image=clean_image,
            question=question,
            answer=correct_answer,
            system_prompt=system_prompt,
        ),
        clean_incorrect=prepare_answer_scoring_input(
            model_interface,
            image=clean_image,
            question=question,
            answer=incorrect_answer,
            system_prompt=system_prompt,
        ),
        corrupt_correct=prepare_answer_scoring_input(
            model_interface,
            image=corrupt_image,
            question=question,
            answer=correct_answer,
            system_prompt=system_prompt,
        ),
        corrupt_incorrect=prepare_answer_scoring_input(
            model_interface,
            image=corrupt_image,
            question=question,
            answer=incorrect_answer,
            system_prompt=system_prompt,
        ),
    )


@torch.inference_mode()
def run_prepared_forward(
    model_interface: Qwen2VLInterface,
    prepared: PreparedAnswerScoringInput,
) -> Any:
    return model_interface.model(
        **prepared.full_inputs,
        return_dict=True,
        use_cache=False,
    )


@torch.inference_mode()
def score_prepared_answer(
    model_interface: Qwen2VLInterface,
    prepared: PreparedAnswerScoringInput,
) -> CandidateScore:
    outputs = run_prepared_forward(model_interface, prepared)
    return _score_prepared_answer_from_outputs(
        answer=prepared.answer,
        prompt_len=prepared.prompt_len,
        full_inputs=prepared.full_inputs,
        outputs=outputs,
    )


@torch.inference_mode()
def score_prepared_answer_with_patching(
    model_interface: Qwen2VLInterface,
    prepared: PreparedAnswerScoringInput,
    *,
    restore_cache: dict[str, torch.Tensor],
    patch_specs: Sequence[ModulePatchSpec],
) -> CandidateScore:
    outputs = run_with_output_patching(
        model_interface.model,
        prepared.full_inputs,
        restore_cache=restore_cache,
        patch_specs=patch_specs,
    )
    return _score_prepared_answer_from_outputs(
        answer=prepared.answer,
        prompt_len=prepared.prompt_len,
        full_inputs=prepared.full_inputs,
        outputs=outputs,
    )


@torch.inference_mode()
def preference_for_prepared_pair(
    model_interface: Qwen2VLInterface,
    *,
    prepared_correct: PreparedAnswerScoringInput,
    prepared_incorrect: PreparedAnswerScoringInput,
) -> AnswerPreference:
    correct_score = score_prepared_answer(model_interface, prepared_correct)
    incorrect_score = score_prepared_answer(model_interface, prepared_incorrect)
    return preference_from_candidate_scores(
        [correct_score, incorrect_score],
        correct_answer=prepared_correct.answer,
        incorrect_answer=prepared_incorrect.answer,
    )


@torch.inference_mode()
def preference_for_prepared_pair_with_patching(
    model_interface: Qwen2VLInterface,
    *,
    prepared_correct: PreparedAnswerScoringInput,
    prepared_incorrect: PreparedAnswerScoringInput,
    correct_restore_cache: dict[str, torch.Tensor],
    incorrect_restore_cache: dict[str, torch.Tensor],
    patch_specs: Sequence[ModulePatchSpec],
) -> AnswerPreference:
    correct_score = score_prepared_answer_with_patching(
        model_interface,
        prepared_correct,
        restore_cache=correct_restore_cache,
        patch_specs=patch_specs,
    )
    incorrect_score = score_prepared_answer_with_patching(
        model_interface,
        prepared_incorrect,
        restore_cache=incorrect_restore_cache,
        patch_specs=patch_specs,
    )
    return preference_from_candidate_scores(
        [correct_score, incorrect_score],
        correct_answer=prepared_correct.answer,
        incorrect_answer=prepared_incorrect.answer,
    )


@torch.inference_mode()
def collect_clean_restore_caches_for_case(
    model_interface: Qwen2VLInterface,
    prepared_case: PreparedTraceCase,
    *,
    module_names: Sequence[str],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Collect clean activations for the correct-answer forward and incorrect-answer forward separately.

    This separation matters because answer scoring is teacher-forced on prompt+answer.
    """
    correct_cache = collect_module_outputs(
        model_interface.model,
        prepared_case.clean_correct.full_inputs,
        module_names=module_names,
    )
    incorrect_cache = collect_module_outputs(
        model_interface.model,
        prepared_case.clean_incorrect.full_inputs,
        module_names=module_names,
    )
    return correct_cache, incorrect_cache


@torch.inference_mode()
def trace_single_token_patch(
    model_interface: Qwen2VLInterface,
    prepared_case: PreparedTraceCase,
    *,
    clean_correct_cache: dict[str, torch.Tensor],
    clean_incorrect_cache: dict[str, torch.Tensor],
    module_name: str,
    token_index: int,
) -> TraceTokenResult:
    patch_spec = make_single_token_patch_spec(
        module_name=module_name,
        token_index=token_index,
    )

    clean_preference = preference_for_prepared_pair(
        model_interface,
        prepared_correct=prepared_case.clean_correct,
        prepared_incorrect=prepared_case.clean_incorrect,
    )
    corrupt_preference = preference_for_prepared_pair(
        model_interface,
        prepared_correct=prepared_case.corrupt_correct,
        prepared_incorrect=prepared_case.corrupt_incorrect,
    )
    restored_preference = preference_for_prepared_pair_with_patching(
        model_interface,
        prepared_correct=prepared_case.corrupt_correct,
        prepared_incorrect=prepared_case.corrupt_incorrect,
        correct_restore_cache=clean_correct_cache,
        incorrect_restore_cache=clean_incorrect_cache,
        patch_specs=[patch_spec],
    )

    comparison = build_trace_comparison(
        clean_score=clean_preference.score_gap,
        corrupt_score=corrupt_preference.score_gap,
        restored_score=restored_preference.score_gap,
    )

    return TraceTokenResult(
        module_name=module_name,
        token_index=token_index,
        clean_preference=clean_preference,
        corrupt_preference=corrupt_preference,
        restored_preference=restored_preference,
        comparison=comparison,
    )


@torch.inference_mode()
def trace_token_window_patch(
    model_interface: Qwen2VLInterface,
    prepared_case: PreparedTraceCase,
    *,
    clean_correct_cache: dict[str, torch.Tensor],
    clean_incorrect_cache: dict[str, torch.Tensor],
    module_name: str,
    start: int,
    end: int,
) -> TraceTokenResult:
    patch_spec = make_token_window_patch_spec(
        module_name=module_name,
        start=start,
        end=end,
    )

    clean_preference = preference_for_prepared_pair(
        model_interface,
        prepared_correct=prepared_case.clean_correct,
        prepared_incorrect=prepared_case.clean_incorrect,
    )
    corrupt_preference = preference_for_prepared_pair(
        model_interface,
        prepared_correct=prepared_case.corrupt_correct,
        prepared_incorrect=prepared_case.corrupt_incorrect,
    )
    restored_preference = preference_for_prepared_pair_with_patching(
        model_interface,
        prepared_correct=prepared_case.corrupt_correct,
        prepared_incorrect=prepared_case.corrupt_incorrect,
        correct_restore_cache=clean_correct_cache,
        incorrect_restore_cache=clean_incorrect_cache,
        patch_specs=[patch_spec],
    )

    comparison = build_trace_comparison(
        clean_score=clean_preference.score_gap,
        corrupt_score=corrupt_preference.score_gap,
        restored_score=restored_preference.score_gap,
    )

    return TraceTokenResult(
        module_name=module_name,
        token_index=start,
        clean_preference=clean_preference,
        corrupt_preference=corrupt_preference,
        restored_preference=restored_preference,
        comparison=comparison,
    )


@torch.inference_mode()
def trace_module_over_tokens(
    model_interface: Qwen2VLInterface,
    prepared_case: PreparedTraceCase,
    show_progress: bool = True,
    *,
    module_name: str,
    token_indices: Sequence[int],
) -> list[TraceTokenResult]:
    clean_correct_cache, clean_incorrect_cache = collect_clean_restore_caches_for_case(
        model_interface,
        prepared_case,
        module_names=[module_name],
    )

    results: list[TraceTokenResult] = []
    token_iter = tqdm(token_indices, desc="Tracing tokens") if show_progress else token_indices
    for token_index in token_iter:
        result = trace_single_token_patch(
            model_interface,
            prepared_case,
            clean_correct_cache=clean_correct_cache,
            clean_incorrect_cache=clean_incorrect_cache,
            module_name=module_name,
            token_index=token_index,
        )
        results.append(result)

    return results


@torch.inference_mode()
def trace_modules_over_tokens(
    model_interface: Qwen2VLInterface,
    prepared_case: PreparedTraceCase,
    *,
    module_names: Sequence[str],
    token_indices: Sequence[int],
    show_progress: bool = True,
) -> tuple[list[list[float]], list[list[TraceTokenResult]]]:
    """
    Returns
    -------
    ie_grid:
        2D list with shape [num_modules][num_tokens]
    result_grid:
        Same shape, but full TraceTokenResult objects
    """
    ie_grid: list[list[float]] = []
    result_grid: list[list[TraceTokenResult]] = []

    module_iter = tqdm(module_names, desc="Tracing modules") if show_progress else module_names

    for module_name in module_iter:
        module_results = trace_module_over_tokens(
            model_interface,
            prepared_case,
            module_name=module_name,
            token_indices=token_indices,
        )
        module_ie = [
            result.comparison.normalized_indirect_effect
            for result in module_results
        ]
        result_grid.append(module_results)
        ie_grid.append(module_ie)

    return ie_grid, result_grid


def get_prompt_token_indices(prepared_case: PreparedTraceCase) -> list[int]:
    """
    Token indices covering the prompt portion only.
    """
    return list(range(prepared_case.prompt_token_count))


def get_last_prompt_token_index(prepared_case: PreparedTraceCase) -> int:
    return prepared_case.prompt_token_count - 1