from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
from torch import nn


PatchTarget = Literal["output"]
IndexLike = slice | Sequence[int] | None


@dataclass(frozen=True)
class ModulePatchSpec:
    """
    Specification for restoring activations at one module.

    Parameters
    ----------
    module_name:
        Exact name from model.named_modules().
    token_indices:
        Which token positions to restore. None means all tokens.
    batch_indices:
        Which batch elements to restore. None means all batch items.
    target:
        Currently only output patching is supported.
    """

    module_name: str
    token_indices: IndexLike = None
    batch_indices: IndexLike = None
    target: PatchTarget = "output"


def get_module_by_name(model: nn.Module, module_name: str) -> nn.Module:
    modules = dict(model.named_modules())
    if module_name not in modules:
        available = list(modules.keys())
        preview = available[:50]
        raise KeyError(
            f"Module {module_name!r} not found in model.named_modules(). "
            f"First available names: {preview}"
        )
    return modules[module_name]


def list_module_names(model: nn.Module, contains: str | None = None) -> list[str]:
    names = [name for name, _ in model.named_modules()]
    if contains is not None:
        names = [name for name in names if contains in name]
    return names


def _extract_primary_tensor(output: Any) -> torch.Tensor:
    """
    Extract the main hidden-state tensor from a module output.

    Supported cases:
    - Tensor
    - tuple/list whose first item is a Tensor
    """
    if torch.is_tensor(output):
        return output

    if isinstance(output, (tuple, list)):
        if len(output) == 0:
            raise TypeError("Module output is an empty tuple/list; cannot patch.")
        if not torch.is_tensor(output[0]):
            raise TypeError(
                f"First element of module output is not a tensor: {type(output[0])}"
            )
        return output[0]

    raise TypeError(
        f"Unsupported module output type for patching: {type(output)}"
    )


def _replace_primary_tensor(output: Any, new_primary: torch.Tensor) -> Any:
    """
    Replace the main hidden-state tensor while preserving output structure.
    """
    if torch.is_tensor(output):
        return new_primary

    if isinstance(output, tuple):
        return (new_primary, *output[1:])

    if isinstance(output, list):
        return [new_primary, *output[1:]]

    raise TypeError(
        f"Unsupported module output type for replacement: {type(output)}"
    )


def _apply_index_patch(
    *,
    corrupted_tensor: torch.Tensor,
    clean_tensor: torch.Tensor,
    batch_indices: IndexLike,
    token_indices: IndexLike,
) -> torch.Tensor:
    """
    Patch selected [batch, token, ...] positions from clean_tensor into corrupted_tensor.

    Assumes the first dimensions follow [batch, seq, ...].
    """
    if corrupted_tensor.shape != clean_tensor.shape:
        raise ValueError(
            f"Shape mismatch during patching: "
            f"corrupted={tuple(corrupted_tensor.shape)} vs clean={tuple(clean_tensor.shape)}"
        )

    patched = corrupted_tensor.clone()

    batch_sel = slice(None) if batch_indices is None else batch_indices
    token_sel = slice(None) if token_indices is None else token_indices

    patched[batch_sel, token_sel, ...] = clean_tensor[batch_sel, token_sel, ...]
    return patched


@torch.inference_mode()
def collect_module_outputs(
    model: nn.Module,
    inputs: dict[str, Any],
    module_names: Sequence[str],
    *,
    clone: bool = True,
    detach: bool = True,
    **forward_kwargs: Any,
) -> dict[str, torch.Tensor]:
    """
    Run one forward pass and cache the primary output tensor of selected modules.
    """
    wanted = set(module_names)
    cache: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(name: str):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            primary = _extract_primary_tensor(output)
            tensor = primary
            if detach:
                tensor = tensor.detach()
            if clone:
                tensor = tensor.clone()
            cache[name] = tensor
        return hook

    for name, module in model.named_modules():
        if name in wanted:
            handles.append(module.register_forward_hook(make_hook(name)))

    try:
        model(**inputs, return_dict=True, use_cache=False, **forward_kwargs)
    finally:
        for handle in handles:
            handle.remove()

    missing = [name for name in module_names if name not in cache]
    if missing:
        raise RuntimeError(
            f"Failed to capture outputs for modules: {missing}"
        )

    return cache


@torch.inference_mode()
def run_with_output_patching(
    model: nn.Module,
    inputs: dict[str, Any],
    *,
    restore_cache: dict[str, torch.Tensor],
    patch_specs: Sequence[ModulePatchSpec],
    **forward_kwargs: Any,
) -> Any:
    """
    Run a forward pass while restoring selected module outputs from a clean cache.
    """
    handles = []

    def make_hook(spec: ModulePatchSpec):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
            if spec.target != "output":
                raise ValueError(f"Unsupported patch target: {spec.target}")

            if spec.module_name not in restore_cache:
                raise KeyError(
                    f"Module {spec.module_name!r} not found in restore_cache."
                )

            clean_primary = restore_cache[spec.module_name]
            corrupted_primary = _extract_primary_tensor(output)

            patched_primary = _apply_index_patch(
                corrupted_tensor=corrupted_primary,
                clean_tensor=clean_primary,
                batch_indices=spec.batch_indices,
                token_indices=spec.token_indices,
            )

            return _replace_primary_tensor(output, patched_primary)

        return hook

    try:
        for spec in patch_specs:
            module = get_module_by_name(model, spec.module_name)
            handles.append(module.register_forward_hook(make_hook(spec)))

        outputs = model(
            **inputs,
            return_dict=True,
            use_cache=False,
            **forward_kwargs,
        )
    finally:
        for handle in handles:
            handle.remove()

    return outputs


def make_single_token_patch_spec(
    module_name: str,
    token_index: int,
    *,
    batch_index: int | None = None,
) -> ModulePatchSpec:
    batch_indices: IndexLike = None if batch_index is None else [batch_index]
    return ModulePatchSpec(
        module_name=module_name,
        token_indices=[token_index],
        batch_indices=batch_indices,
        target="output",
    )


def make_token_window_patch_spec(
    module_name: str,
    start: int,
    end: int,
    *,
    batch_index: int | None = None,
) -> ModulePatchSpec:
    batch_indices: IndexLike = None if batch_index is None else [batch_index]
    return ModulePatchSpec(
        module_name=module_name,
        token_indices=slice(start, end),
        batch_indices=batch_indices,
        target="output",
    )