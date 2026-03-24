from __future__ import annotations

from typing import Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.vlm_vis.tracing import TraceTokenResult, aggregate_trace_grid


AggregateName = Literal["mean", "max", "median"]


def shorten_module_name(name: str, keep_parts: int = 3) -> str:
    parts = name.split(".")
    if len(parts) <= keep_parts:
        return name
    return ".".join(parts[-keep_parts:])


def extract_ie_grid(result_grid: Sequence[Sequence[TraceTokenResult]]) -> list[list[float]]:
    return [
        [result.comparison.normalized_indirect_effect for result in row]
        for row in result_grid
    ]


def extract_raw_recovery_grid(result_grid: Sequence[Sequence[TraceTokenResult]]) -> list[list[float]]:
    return [
        [result.comparison.raw_recovery for result in row]
        for row in result_grid
    ]


def plot_trace_heatmap(
    grid: Sequence[Sequence[float]],
    module_names: Sequence[str],
    token_indices: Sequence[int],
    *,
    title: str | None = None,
    figsize: tuple[float, float] = (12.0, 8.0),
    module_name_style: Literal["full", "short"] = "short",
    keep_parts: int = 3,
    annotate: bool = False,
):
    arr = np.array(grid, dtype=float)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(arr, aspect="auto")

    if module_name_style == "short":
        ylabels = [shorten_module_name(name, keep_parts=keep_parts) for name in module_names]
    else:
        ylabels = list(module_names)

    ax.set_yticks(np.arange(len(module_names)))
    ax.set_yticklabels(ylabels)

    n_tokens = len(token_indices)
    if n_tokens <= 20:
        xticks = np.arange(n_tokens)
        xticklabels = [str(t) for t in token_indices]
    else:
        step = max(1, n_tokens // 12)
        xticks = np.arange(0, n_tokens, step)
        xticklabels = [str(token_indices[i]) for i in xticks]

    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, rotation=45, ha="right")

    ax.set_xlabel("Token index")
    ax.set_ylabel("Module")

    if title is not None:
        ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Normalized indirect effect")

    if annotate and arr.shape[0] <= 12 and arr.shape[1] <= 20:
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center")

    fig.tight_layout()
    return fig, ax


def plot_module_aggregate_curve(
    grid: Sequence[Sequence[float]],
    module_names: Sequence[str],
    *,
    aggregate: AggregateName = "max",
    title: str | None = None,
    figsize: tuple[float, float] = (12.0, 4.5),
    module_name_style: Literal["full", "short"] = "short",
    keep_parts: int = 3,
):
    values = aggregate_trace_grid(grid, axis="layers", aggregate=aggregate)

    if module_name_style == "short":
        xlabels = [shorten_module_name(name, keep_parts=keep_parts) for name in module_names]
    else:
        xlabels = list(module_names)

    x = np.arange(len(values))

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, values, marker="o")

    if len(xlabels) <= 20:
        tick_idx = x
    else:
        step = max(1, len(xlabels) // 12)
        tick_idx = x[::step]

    ax.set_xticks(tick_idx)
    ax.set_xticklabels([xlabels[i] for i in tick_idx], rotation=45, ha="right")

    ax.set_ylabel(f"{aggregate} normalized indirect effect")
    ax.set_xlabel("Module")

    if title is not None:
        ax.set_title(title)

    fig.tight_layout()
    return fig, ax


def plot_token_aggregate_curve(
    grid: Sequence[Sequence[float]],
    token_indices: Sequence[int],
    *,
    aggregate: AggregateName = "max",
    title: str | None = None,
    figsize: tuple[float, float] = (10.0, 4.5),
):
    values = aggregate_trace_grid(grid, axis="tokens", aggregate=aggregate)

    x = np.arange(len(values))

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, values, marker="o")

    if len(token_indices) <= 20:
        tick_idx = x
    else:
        step = max(1, len(token_indices) // 12)
        tick_idx = x[::step]

    ax.set_xticks(tick_idx)
    ax.set_xticklabels([str(token_indices[i]) for i in tick_idx], rotation=45, ha="right")

    ax.set_ylabel(f"{aggregate} normalized indirect effect")
    ax.set_xlabel("Token index")

    if title is not None:
        ax.set_title(title)

    fig.tight_layout()
    return fig, ax