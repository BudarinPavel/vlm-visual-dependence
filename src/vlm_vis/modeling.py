from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


@dataclass
class ModelBundle:
    model_name: str
    model: Qwen2VLForConditionalGeneration
    processor: AutoProcessor
    device: str
    dtype: torch.dtype


def resolve_torch_dtype(dtype: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[key]


def get_default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_qwen2_vl(
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
    dtype: str = "bfloat16",
    device_map: str = "auto",
    use_fast_processor: bool = True,
    local_files_only: bool = False,
) -> ModelBundle:
    torch_dtype = resolve_torch_dtype(dtype)

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        local_files_only=local_files_only,
    )

    processor = AutoProcessor.from_pretrained(
        model_name,
        use_fast=use_fast_processor,
        local_files_only=local_files_only,
    )

    device = get_default_device()
    return ModelBundle(
        model_name=model_name,
        model=model,
        processor=processor,
        device=device,
        dtype=torch_dtype,
    )


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_param_count(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)


def print_model_summary(bundle: ModelBundle) -> None:
    total, trainable = count_parameters(bundle.model)
    print(f"Model:      {bundle.model_name}")
    print(f"Device:     {bundle.device}")
    print(f"Dtype:      {bundle.dtype}")
    print(f"Total params:     {format_param_count(total)}")
    print(f"Trainable params: {format_param_count(trainable)}")