from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import ast
from typing import Any, Iterable, Literal, Sequence

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from PIL import Image


Condition = Literal["original", "counterfactual"]
QuestionMode = Literal["visual_evidence", "prior_knowledge"]


@dataclass(frozen=True)
class VisualCounterfactExample:
    """
    Single QA-style condition derived from Visual CounterFact.

    For the color split:
    - original image       -> target = correct_answer
    - counterfactual image -> target = incorrect_answer
    """

    example_id: str
    split: str
    condition: Condition
    object_name: str
    prompt: str
    image: Image.Image
    target_answers: tuple[str, ...]
    distractor_answers: tuple[str, ...]
    metadata: dict[str, Any]

    @property
    def primary_target(self) -> str:
        return self.target_answers[0]

    @property
    def primary_distractor(self) -> str:
        return self.distractor_answers[0]


@dataclass(frozen=True)
class VisualCounterfactPair:
    """
    One raw row represented as an original / counterfactual pair.
    """

    example_id: str
    split: str
    object_name: str
    prompt_visual: str
    prompt_prior: str
    original_image: Image.Image
    counterfactual_image: Image.Image
    original_answers: tuple[str, ...]
    counterfactual_answers: tuple[str, ...]
    metadata: dict[str, Any]

    def to_examples(
        self,
        question_mode: QuestionMode = "visual_evidence",
    ) -> tuple[VisualCounterfactExample, VisualCounterfactExample]:
        if question_mode == "visual_evidence":
            prompt = self.prompt_visual
        elif question_mode == "prior_knowledge":
            prompt = self.prompt_prior
        else:
            raise ValueError(f"Unsupported question_mode: {question_mode}")

        original = VisualCounterfactExample(
            example_id=self.example_id,
            split=self.split,
            condition="original",
            object_name=self.object_name,
            prompt=prompt,
            image=self.original_image,
            target_answers=self.original_answers,
            distractor_answers=self.counterfactual_answers,
            metadata={**self.metadata, "pair_condition": "original"},
        )

        counterfactual = VisualCounterfactExample(
            example_id=self.example_id,
            split=self.split,
            condition="counterfactual",
            object_name=self.object_name,
            prompt=prompt,
            image=self.counterfactual_image,
            target_answers=self.counterfactual_answers,
            distractor_answers=self.original_answers,
            metadata={**self.metadata, "pair_condition": "counterfactual"},
        )

        return original, counterfactual


def _repo_root() -> Path:
    # .../vlm-visual-dependence/src/vlm_vis/data/visual_counterfact.py
    # parents[3] = .../vlm-visual-dependence
    return Path(__file__).resolve().parents[3]


def _default_local_candidates() -> list[Path]:
    raw_dir = _repo_root() / "data" / "raw"
    return [
        raw_dir / "visual_counterfact_color",  # preferred for current experiments
        raw_dir / "visual_counterfact_hf",     # optional full DatasetDict backup
    ]


def _ensure_tuple_of_str(value: Any) -> tuple[str, ...]:
    if value is None:
        return tuple()

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return tuple()

        # handle stringified lists like "['green']"
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, (list, tuple)):
                    out = [str(x).strip() for x in parsed if str(x).strip()]
                    return tuple(out)
            except (SyntaxError, ValueError):
                pass

        return (value,)

    if isinstance(value, Sequence):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            item_str = str(item).strip()
            if item_str:
                out.append(item_str)
        return tuple(out)

    value_str = str(value).strip()
    return (value_str,) if value_str else tuple()


def _make_visual_prompt(split: str, object_name: str, row: dict[str, Any]) -> str:
    if split == "color":
        return f"What color is this {object_name}?"

    if split == "size":
        obj_a = row.get("object_a")
        obj_b = row.get("object_b")
        if obj_a and obj_b:
            return f"Which object is bigger in this image, the {obj_a} or the {obj_b}?"
        return "Which object is bigger in this image?"

    raise ValueError(f"Unsupported split: {split}")


def _make_prior_prompt(split: str, object_name: str, row: dict[str, Any]) -> str:
    if split == "color":
        return f"What color are most {object_name}s?"

    if split == "size":
        obj_a = row.get("object_a")
        obj_b = row.get("object_b")
        if obj_a and obj_b:
            return f"In the real world, which is usually bigger: a {obj_a} or a {obj_b}?"
        return "In the real world, which object is usually bigger?"

    raise ValueError(f"Unsupported split: {split}")


def _row_to_pair(
    row: dict[str, Any],
    split: str,
    row_idx: int,
) -> VisualCounterfactPair:
    object_name = str(row["object"]).strip()

    original_answers = _ensure_tuple_of_str(row.get("correct_answer"))
    counterfactual_answers = _ensure_tuple_of_str(row.get("incorrect_answer"))

    if not original_answers:
        raise ValueError(f"Row {row_idx}: empty correct_answer")
    if not counterfactual_answers:
        raise ValueError(f"Row {row_idx}: empty incorrect_answer")

    prompt_visual = _make_visual_prompt(split=split, object_name=object_name, row=row)
    prompt_prior = _make_prior_prompt(split=split, object_name=object_name, row=row)

    metadata = {
        "hf_row_idx": row_idx,
        "raw_keys": sorted(row.keys()),
    }

    return VisualCounterfactPair(
        example_id=f"{split}_{row_idx:05d}",
        split=split,
        object_name=object_name,
        prompt_visual=prompt_visual,
        prompt_prior=prompt_prior,
        original_image=row["original_image"],
        counterfactual_image=row["counterfact_image"],
        original_answers=original_answers,
        counterfactual_answers=counterfactual_answers,
        metadata=metadata,
    )


def _load_dataset_from_local_path(local_path: Path) -> Dataset | DatasetDict:
    if not local_path.exists():
        raise FileNotFoundError(f"Local dataset path does not exist: {local_path}")
    return load_from_disk(str(local_path))


def _select_split_from_loaded(
    loaded: Dataset | DatasetDict,
    split: Literal["color", "size"],
) -> Dataset:
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise ValueError(
                f"Split '{split}' not found in local DatasetDict. "
                f"Available splits: {list(loaded.keys())}"
            )
        return loaded[split]

    if isinstance(loaded, Dataset):
        return loaded

    raise TypeError(f"Unexpected loaded dataset type: {type(loaded)}")


def _load_vcf_split(
    split: Literal["color", "size"],
    dataset_name_or_path: str | Path = "mgolov/Visual-Counterfact",
) -> Dataset:
    """
    Loading order:
    1) explicit local path, if it exists
    2) repo-local fallback paths in data/raw/
    3) Hugging Face Hub
    """
    candidate = Path(str(dataset_name_or_path))
    if candidate.exists():
        loaded = _load_dataset_from_local_path(candidate)
        return _select_split_from_loaded(loaded, split=split)

    for local_path in _default_local_candidates():
        if local_path.exists():
            loaded = _load_dataset_from_local_path(local_path)
            return _select_split_from_loaded(loaded, split=split)

    try:
        return load_dataset(str(dataset_name_or_path), split=split)
    except Exception as e:
        local_candidates_str = "\n".join(
            f"   - {str(path)}" for path in _default_local_candidates()
        )
        raise RuntimeError(
            f"Could not load Visual CounterFact split='{split}' from HF Hub, "
            "and no local copy was found.\n\n"
            "Tried repo-local paths:\n"
            f"{local_candidates_str}\n\n"
            "Offline preparation:\n"
            f"1) On a machine with internet, run:\n"
            f"   from datasets import load_dataset\n"
            f"   ds = load_dataset('mgolov/Visual-Counterfact', split='{split}')\n"
            f"   ds.save_to_disk('visual_counterfact_{split}')\n"
            f"2) Zip that folder and upload it to:\n"
            f"   <repo>/data/raw/visual_counterfact_{split}\n"
            "3) Re-run the notebook/script.\n\n"
            f"Original error: {type(e).__name__}: {e}"
        ) from e


def load_visual_counterfact_pairs(
    split: Literal["color", "size"] = "color",
    *,
    dataset_name_or_path: str | Path = "mgolov/Visual-Counterfact",
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> list[VisualCounterfactPair]:
    """
    Load Visual CounterFact as paired original / counterfactual examples.

    Works in both modes:
    - online: downloads from HF Hub
    - restricted/offline: loads from a local save_to_disk() directory
    """
    ds = _load_vcf_split(split=split, dataset_name_or_path=dataset_name_or_path)

    if shuffle:
        ds = ds.shuffle(seed=seed)

    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    pairs: list[VisualCounterfactPair] = []
    for row_idx, row in enumerate(ds):
        pairs.append(_row_to_pair(row=row, split=split, row_idx=row_idx))

    return pairs


def load_visual_counterfact_examples(
    split: Literal["color", "size"] = "color",
    *,
    dataset_name_or_path: str | Path = "mgolov/Visual-Counterfact",
    question_mode: QuestionMode = "visual_evidence",
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> list[VisualCounterfactExample]:
    pairs = load_visual_counterfact_pairs(
        split=split,
        dataset_name_or_path=dataset_name_or_path,
        limit=limit,
        shuffle=shuffle,
        seed=seed,
    )

    examples: list[VisualCounterfactExample] = []
    for pair in pairs:
        original, counterfactual = pair.to_examples(question_mode=question_mode)
        examples.extend([original, counterfactual])

    return examples


def iter_visual_counterfact_examples(
    split: Literal["color", "size"] = "color",
    *,
    dataset_name_or_path: str | Path = "mgolov/Visual-Counterfact",
    question_mode: QuestionMode = "visual_evidence",
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> Iterable[VisualCounterfactExample]:
    yield from load_visual_counterfact_examples(
        split=split,
        dataset_name_or_path=dataset_name_or_path,
        question_mode=question_mode,
        limit=limit,
        shuffle=shuffle,
        seed=seed,
    )