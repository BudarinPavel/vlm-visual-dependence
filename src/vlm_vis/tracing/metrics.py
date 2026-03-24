from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median
from typing import Iterable, Literal, Sequence

from src.vlm_vis.models import CandidateScore


AggregateName = Literal["mean", "max", "median"]


@dataclass(frozen=True)
class AnswerPreference:
    """
    Preference score for a correct-vs-incorrect answer comparison.

    score_gap is the main scalar we will use for causal tracing:
        score_gap = score(correct) - score(incorrect)

    Higher is better.
    """

    correct_answer: str
    incorrect_answer: str
    correct_score: float
    incorrect_score: float
    score_gap: float
    preferred_answer: str
    is_correct_preferred: bool


@dataclass(frozen=True)
class TraceComparison:
    """
    ROME-style scalar comparison between clean / corrupt / restored runs.

    Definitions:
    - clean_score: scalar preference in the clean/original run
    - corrupt_score: scalar preference in the corrupted run
    - restored_score: scalar preference after restoring one state or window
    - raw_recovery: restored_score - corrupt_score
    - normalized_indirect_effect:
          (restored - corrupt) / (clean - corrupt)

    Interpretation:
    - ~1.0 : restoration nearly fully recovers the clean behavior
    - ~0.0 : restoration has little effect
    - <0.0 : restoration hurts
    """

    clean_score: float
    corrupt_score: float
    restored_score: float
    raw_recovery: float
    total_recoverable_gap: float
    normalized_indirect_effect: float


def _normalize_answer_text(answer: str) -> str:
    return answer.strip()


def _select_candidate_value(
    score: CandidateScore,
    *,
    use_avg_logprob: bool = False,
) -> float:
    return score.avg_logprob if use_avg_logprob else score.total_logprob


def preference_from_candidate_scores(
    candidate_scores: Sequence[CandidateScore],
    *,
    correct_answer: str,
    incorrect_answer: str,
    use_avg_logprob: bool = False,
) -> AnswerPreference:
    """
    Build the main scalar preference object from scored answer options.

    Parameters
    ----------
    candidate_scores:
        Output of model.score_answer_options(...).
    correct_answer:
        The visually correct target answer for this condition.
    incorrect_answer:
        The distractor / counterfactual answer.
    use_avg_logprob:
        If True, use avg_logprob instead of total_logprob.
        For one-token answers this makes no difference.
    """
    if len(candidate_scores) == 0:
        raise ValueError("candidate_scores is empty")

    score_by_answer = {
        _normalize_answer_text(score.answer): score
        for score in candidate_scores
    }

    correct_key = _normalize_answer_text(correct_answer)
    incorrect_key = _normalize_answer_text(incorrect_answer)

    if correct_key not in score_by_answer:
        raise KeyError(
            f"Correct answer {correct_answer!r} not found in candidate_scores. "
            f"Available answers: {list(score_by_answer.keys())}"
        )
    if incorrect_key not in score_by_answer:
        raise KeyError(
            f"Incorrect answer {incorrect_answer!r} not found in candidate_scores. "
            f"Available answers: {list(score_by_answer.keys())}"
        )

    correct_candidate = score_by_answer[correct_key]
    incorrect_candidate = score_by_answer[incorrect_key]

    correct_value = _select_candidate_value(
        correct_candidate,
        use_avg_logprob=use_avg_logprob,
    )
    incorrect_value = _select_candidate_value(
        incorrect_candidate,
        use_avg_logprob=use_avg_logprob,
    )

    score_gap = correct_value - incorrect_value

    if correct_value >= incorrect_value:
        preferred_answer = correct_candidate.answer
        is_correct_preferred = True
    else:
        preferred_answer = incorrect_candidate.answer
        is_correct_preferred = False

    return AnswerPreference(
        correct_answer=correct_candidate.answer,
        incorrect_answer=incorrect_candidate.answer,
        correct_score=correct_value,
        incorrect_score=incorrect_value,
        score_gap=score_gap,
        preferred_answer=preferred_answer,
        is_correct_preferred=is_correct_preferred,
    )


def compute_score_gap(
    *,
    correct_score: float,
    incorrect_score: float,
) -> float:
    """
    Main scalar used for tracing:
        gap = score(correct) - score(incorrect)
    """
    return float(correct_score - incorrect_score)


def compute_raw_recovery(
    *,
    corrupt_score: float,
    restored_score: float,
) -> float:
    """
    Raw restoration effect:
        restored - corrupt
    """
    return float(restored_score - corrupt_score)


def compute_total_recoverable_gap(
    *,
    clean_score: float,
    corrupt_score: float,
) -> float:
    """
    Total amount of recoverable signal:
        clean - corrupt
    """
    return float(clean_score - corrupt_score)


def compute_normalized_indirect_effect(
    *,
    clean_score: float,
    corrupt_score: float,
    restored_score: float,
    eps: float = 1e-8,
    clip: float | None = None,
) -> float:
    """
    ROME-style normalized indirect effect:

        IE = (restored - corrupt) / (clean - corrupt)

    Notes
    -----
    - If clean and corrupt are nearly identical, the denominator is unstable.
      In that case we return 0.0.
    - Optionally clip the result to [-clip, clip].
    """
    numerator = restored_score - corrupt_score
    denominator = clean_score - corrupt_score

    if abs(denominator) < eps:
        return 0.0

    value = float(numerator / denominator)

    if clip is not None:
        value = max(-clip, min(clip, value))

    return value


def build_trace_comparison(
    *,
    clean_score: float,
    corrupt_score: float,
    restored_score: float,
    eps: float = 1e-8,
    clip: float | None = None,
) -> TraceComparison:
    raw_recovery = compute_raw_recovery(
        corrupt_score=corrupt_score,
        restored_score=restored_score,
    )
    total_recoverable_gap = compute_total_recoverable_gap(
        clean_score=clean_score,
        corrupt_score=corrupt_score,
    )
    normalized_indirect_effect = compute_normalized_indirect_effect(
        clean_score=clean_score,
        corrupt_score=corrupt_score,
        restored_score=restored_score,
        eps=eps,
        clip=clip,
    )

    return TraceComparison(
        clean_score=float(clean_score),
        corrupt_score=float(corrupt_score),
        restored_score=float(restored_score),
        raw_recovery=float(raw_recovery),
        total_recoverable_gap=float(total_recoverable_gap),
        normalized_indirect_effect=float(normalized_indirect_effect),
    )


def aggregate_trace_values(
    values: Sequence[float],
    *,
    aggregate: AggregateName = "mean",
) -> float:
    """
    Aggregate a collection of scalar trace values, e.g.:
    - all tokens in a layer
    - all examples in a dataset slice
    """
    if len(values) == 0:
        raise ValueError("values is empty")

    if aggregate == "mean":
        return float(mean(values))
    if aggregate == "max":
        return float(max(values))
    if aggregate == "median":
        return float(median(values))

    raise ValueError(f"Unsupported aggregate: {aggregate}")


def aggregate_trace_grid(
    grid: Sequence[Sequence[float]],
    *,
    axis: Literal["layers", "tokens"],
    aggregate: AggregateName = "mean",
) -> list[float]:
    """
    Aggregate a 2D token-by-layer grid.

    Expected convention:
    - grid[layer_idx][token_idx]

    axis="layers":
        aggregate over tokens for each layer
        -> returns one scalar per layer

    axis="tokens":
        aggregate over layers for each token
        -> returns one scalar per token
    """
    if len(grid) == 0:
        return []

    n_layers = len(grid)
    n_tokens = len(grid[0])

    if axis == "layers":
        return [
            aggregate_trace_values(row, aggregate=aggregate)
            for row in grid
        ]

    if axis == "tokens":
        out: list[float] = []
        for token_idx in range(n_tokens):
            col = [grid[layer_idx][token_idx] for layer_idx in range(n_layers)]
            out.append(aggregate_trace_values(col, aggregate=aggregate))
        return out

    raise ValueError(f"Unsupported axis: {axis}")


def accuracy_from_preferences(
    preferences: Iterable[AnswerPreference],
) -> float:
    """
    Fraction of examples where the correct answer is preferred.
    """
    prefs = list(preferences)
    if len(prefs) == 0:
        raise ValueError("preferences is empty")

    correct = sum(int(p.is_correct_preferred) for p in prefs)
    return correct / len(prefs)