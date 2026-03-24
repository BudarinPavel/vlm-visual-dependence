from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image


def load_image(image_path: str | Path) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    return image


def build_single_image_messages(question: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": question},
            ],
        }
    ]


def build_text_only_messages(question: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": question},
            ],
        }
    ]


def apply_chat_template(processor, messages, add_generation_prompt: bool = True) -> str:
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )
    return text


def prepare_vision_inputs(processor, image, question: str):
    messages = build_single_image_messages(question)
    text = apply_chat_template(processor, messages)

    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    return inputs, messages, text


def prepare_text_only_inputs(processor, question: str):
    messages = build_text_only_messages(question)
    text = apply_chat_template(processor, messages)

    inputs = processor(
        text=[text],
        padding=True,
        return_tensors="pt",
    )
    return inputs, messages, text