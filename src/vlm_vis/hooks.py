from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch


@dataclass
class ActivationCache:
    outputs: dict[str, torch.Tensor] = field(default_factory=dict)

    def clear(self) -> None:
        self.outputs.clear()

    def save(self, name: str, tensor: torch.Tensor) -> None:
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        if torch.is_tensor(tensor):
            self.outputs[name] = tensor.detach().cpu()


@dataclass
class HookManager:
    hooks: list = field(default_factory=list)

    def add(self, handle) -> None:
        self.hooks.append(handle)

    def remove_all(self) -> None:
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()


def make_activation_saver(cache: ActivationCache, name: str) -> Callable:
    def hook_fn(module, inputs, output):
        cache.save(name, output)
    return hook_fn


def register_forward_hooks_by_name(
    model: torch.nn.Module,
    target_names: list[str],
    cache: ActivationCache,
) -> HookManager:
    manager = HookManager()
    name_set = set(target_names)

    for name, module in model.named_modules():
        if name in name_set:
            handle = module.register_forward_hook(make_activation_saver(cache, name))
            manager.add(handle)

    return manager


def find_module_names(
    model: torch.nn.Module,
    contains: list[str] | None = None,
) -> list[str]:
    contains = contains or []
    matches = []

    for name, _ in model.named_modules():
        if all(token in name for token in contains):
            matches.append(name)

    return matches


def print_matching_module_names(
    model: torch.nn.Module,
    keywords: list[str],
    max_per_keyword: int = 50,
) -> None:
    for keyword in keywords:
        print(f"\n=== keyword: {keyword} ===")
        cnt = 0
        for name, _ in model.named_modules():
            if keyword in name:
                print(name)
                cnt += 1
                if cnt >= max_per_keyword:
                    print("... truncated ...")
                    break
        if cnt == 0:
            print("No matches found.")