from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageFilter


CorruptionMode = Literal[
    "identity",
    "drop_image",
    "gaussian_noise",
    "grayscale",
    "blur",
    "box_mask",
    "shuffle_patches",
]


@dataclass(frozen=True)
class ImageCorruptionSpec:
    """
    Specification for image-space corruption.

    Parameters
    ----------
    mode:
        Corruption type.
    severity:
        Generic strength parameter in [0, 1].
    patch_size:
        Patch size for shuffle_patches.
    seed:
        RNG seed for deterministic corruptions.
    """

    mode: CorruptionMode
    severity: float = 0.5
    patch_size: int = 32
    seed: int = 42


@dataclass(frozen=True)
class CorruptionResult:
    """
    Result of applying an image corruption.

    corrupted_image:
        None for drop_image mode, otherwise a PIL image.
    metadata:
        Useful debug info for logging and plotting.
    """

    corrupted_image: Image.Image | None
    metadata: dict[str, Any]


def _ensure_rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _clip_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def _pil_to_np(image: Image.Image) -> np.ndarray:
    return np.array(_ensure_rgb(image), dtype=np.uint8)


def _np_to_pil(x: np.ndarray) -> Image.Image:
    return Image.fromarray(_clip_uint8(x), mode="RGB")


def _apply_identity(image: Image.Image, spec: ImageCorruptionSpec) -> CorruptionResult:
    return CorruptionResult(
        corrupted_image=_ensure_rgb(image),
        metadata={
            "mode": spec.mode,
            "severity": spec.severity,
            "patch_size": spec.patch_size,
            "seed": spec.seed,
        },
    )


def _apply_drop_image(image: Image.Image, spec: ImageCorruptionSpec) -> CorruptionResult:
    return CorruptionResult(
        corrupted_image=None,
        metadata={
            "mode": spec.mode,
            "severity": spec.severity,
            "patch_size": spec.patch_size,
            "seed": spec.seed,
        },
    )


def _apply_gaussian_noise(image: Image.Image, spec: ImageCorruptionSpec) -> CorruptionResult:
    arr = _pil_to_np(image).astype(np.float32)
    rng = _rng(spec.seed)

    # severity in [0,1] -> std in [0, 100]
    noise_std = float(spec.severity) * 100.0
    noise = rng.normal(loc=0.0, scale=noise_std, size=arr.shape)
    corrupted = arr + noise

    return CorruptionResult(
        corrupted_image=_np_to_pil(corrupted),
        metadata={
            "mode": spec.mode,
            "severity": spec.severity,
            "noise_std": noise_std,
            "patch_size": spec.patch_size,
            "seed": spec.seed,
        },
    )


def _apply_grayscale(image: Image.Image, spec: ImageCorruptionSpec) -> CorruptionResult:
    rgb = _ensure_rgb(image)
    gray = rgb.convert("L").convert("RGB")

    alpha = float(np.clip(spec.severity, 0.0, 1.0))
    blended = Image.blend(rgb, gray, alpha=alpha)

    return CorruptionResult(
        corrupted_image=blended,
        metadata={
            "mode": spec.mode,
            "severity": spec.severity,
            "patch_size": spec.patch_size,
            "seed": spec.seed,
        },
    )


def _apply_blur(image: Image.Image, spec: ImageCorruptionSpec) -> CorruptionResult:
    rgb = _ensure_rgb(image)

    # severity in [0,1] -> radius in [0,10]
    radius = float(spec.severity) * 10.0
    blurred = rgb.filter(ImageFilter.GaussianBlur(radius=radius))

    return CorruptionResult(
        corrupted_image=blurred,
        metadata={
            "mode": spec.mode,
            "severity": spec.severity,
            "blur_radius": radius,
            "patch_size": spec.patch_size,
            "seed": spec.seed,
        },
    )


def _apply_box_mask(image: Image.Image, spec: ImageCorruptionSpec) -> CorruptionResult:
    arr = _pil_to_np(image).copy()
    h, w, c = arr.shape

    severity = float(np.clip(spec.severity, 0.0, 1.0))

    # mask side fraction roughly from 10% to 80%
    frac = 0.10 + 0.70 * severity
    box_h = max(1, int(round(h * frac)))
    box_w = max(1, int(round(w * frac)))

    rng = _rng(spec.seed)
    top = int(rng.integers(0, max(1, h - box_h + 1)))
    left = int(rng.integers(0, max(1, w - box_w + 1)))

    arr[top : top + box_h, left : left + box_w, :] = 0

    return CorruptionResult(
        corrupted_image=_np_to_pil(arr),
        metadata={
            "mode": spec.mode,
            "severity": spec.severity,
            "box_top": top,
            "box_left": left,
            "box_h": box_h,
            "box_w": box_w,
            "patch_size": spec.patch_size,
            "seed": spec.seed,
        },
    )


def _apply_shuffle_patches(image: Image.Image, spec: ImageCorruptionSpec) -> CorruptionResult:
    arr = _pil_to_np(image)
    h, w, c = arr.shape

    patch_size = max(1, int(spec.patch_size))
    rng = _rng(spec.seed)

    n_rows = h // patch_size
    n_cols = w // patch_size

    if n_rows == 0 or n_cols == 0:
        return CorruptionResult(
            corrupted_image=_ensure_rgb(image),
            metadata={
                "mode": spec.mode,
                "severity": spec.severity,
                "patch_size": patch_size,
                "seed": spec.seed,
                "note": "image too small for patch shuffling; returned identity",
            },
        )

    cropped_h = n_rows * patch_size
    cropped_w = n_cols * patch_size
    cropped = arr[:cropped_h, :cropped_w, :]

    patches = []
    for r in range(n_rows):
        for c_idx in range(n_cols):
            r0 = r * patch_size
            c0 = c_idx * patch_size
            patches.append(cropped[r0 : r0 + patch_size, c0 : c0 + patch_size, :])

    patches = np.stack(patches, axis=0)

    total_patches = patches.shape[0]
    perm = np.arange(total_patches)

    # severity determines fraction of patches to shuffle
    frac = float(np.clip(spec.severity, 0.0, 1.0))
    num_to_shuffle = int(round(total_patches * frac))

    if num_to_shuffle > 1:
        chosen = rng.choice(total_patches, size=num_to_shuffle, replace=False)
        shuffled = chosen.copy()
        rng.shuffle(shuffled)
        perm[chosen] = perm[shuffled]

    shuffled_patches = patches[perm]

    out = cropped.copy()
    idx = 0
    for r in range(n_rows):
        for c_idx in range(n_cols):
            r0 = r * patch_size
            c0 = c_idx * patch_size
            out[r0 : r0 + patch_size, c0 : c0 + patch_size, :] = shuffled_patches[idx]
            idx += 1

    # preserve border if image size is not divisible by patch_size
    full_out = arr.copy()
    full_out[:cropped_h, :cropped_w, :] = out

    return CorruptionResult(
        corrupted_image=_np_to_pil(full_out),
        metadata={
            "mode": spec.mode,
            "severity": spec.severity,
            "patch_size": patch_size,
            "num_patches": total_patches,
            "num_shuffled": num_to_shuffle,
            "seed": spec.seed,
        },
    )


def corrupt_image(
    image: Image.Image,
    spec: ImageCorruptionSpec,
) -> CorruptionResult:
    """
    Apply a deterministic image-space corruption.

    Supported modes:
    - identity
    - drop_image
    - gaussian_noise
    - grayscale
    - blur
    - box_mask
    - shuffle_patches
    """
    if spec.mode == "identity":
        return _apply_identity(image, spec)
    if spec.mode == "drop_image":
        return _apply_drop_image(image, spec)
    if spec.mode == "gaussian_noise":
        return _apply_gaussian_noise(image, spec)
    if spec.mode == "grayscale":
        return _apply_grayscale(image, spec)
    if spec.mode == "blur":
        return _apply_blur(image, spec)
    if spec.mode == "box_mask":
        return _apply_box_mask(image, spec)
    if spec.mode == "shuffle_patches":
        return _apply_shuffle_patches(image, spec)

    raise ValueError(f"Unsupported corruption mode: {spec.mode}")


def make_default_corruption_specs() -> list[ImageCorruptionSpec]:
    """
    A small default corruption set for quick debugging / ablation.
    """
    return [
        ImageCorruptionSpec(mode="identity", severity=0.0, seed=42),
        ImageCorruptionSpec(mode="drop_image", severity=1.0, seed=42),
        ImageCorruptionSpec(mode="grayscale", severity=1.0, seed=42),
        ImageCorruptionSpec(mode="blur", severity=0.6, seed=42),
        ImageCorruptionSpec(mode="box_mask", severity=0.5, seed=42),
        ImageCorruptionSpec(mode="gaussian_noise", severity=0.4, seed=42),
        ImageCorruptionSpec(mode="shuffle_patches", severity=0.8, patch_size=32, seed=42),
    ]