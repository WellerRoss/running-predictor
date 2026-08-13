"""Expanding-window leave-one-out validation, time-ordered.

At the dataset sizes this project expects (dozens to low hundreds of rows even after
backfill), these numbers indicate whether the pipeline runs end-to-end and whether
calibration is roughly sane — not that the model is statistically validated. Don't
over-read a specific pinball-loss number at this n; see EvaluationResult.small_n_caveat
and docs/modeling.md.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np

from running_predictor.models.monotonic import enforce_monotonic_quantiles
from running_predictor.models.protocol import PredictionModel

_SMALL_N_THRESHOLD = 100


@dataclass
class EvaluationResult:
    n_examples: int
    quantile_levels: list[float]
    pinball_loss_by_quantile: dict[float, float]
    coverage_by_quantile: dict[float, float]
    raw_crossing_rate: float  # fraction of test predictions where the model's raw
    # (pre-correction) quantile output was non-monotonic — a diagnostic on the
    # step-up model's stability at this n, not a pass/fail gate.
    small_n_caveat: bool


def _pinball_loss(y_true: float, y_pred: float, q: float) -> float:
    diff = y_true - y_pred
    return max(q * diff, (q - 1) * diff)


def _is_crossing(row: np.ndarray) -> bool:
    return bool(np.any(np.diff(row) < 0))


def expanding_window_splits(n: int, min_train_size: int = 5) -> Iterator[tuple[list[int], int]]:
    """Assumes the caller's X/y are already sorted by time ascending. Yields
    (train_indices, test_index) where train_indices are always strictly earlier than
    test_index — no leakage by construction."""
    for i in range(min_train_size, n):
        yield list(range(i)), i


def evaluate(
    model_factory: Callable[[], PredictionModel],
    X: np.ndarray,
    y: np.ndarray,
    quantile_levels: list[float],
    min_train_size: int = 5,
) -> EvaluationResult:
    n = len(X)
    losses: dict[float, list[float]] = {q: [] for q in quantile_levels}
    hits: dict[float, list[float]] = {q: [] for q in quantile_levels}
    crossing_flags: list[bool] = []

    for train_idx, test_idx in expanding_window_splits(n, min_train_size):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        raw_preds = model.predict_quantiles(X[test_idx : test_idx + 1], quantile_levels)
        crossing_flags.append(_is_crossing(raw_preds[0]))
        preds = enforce_monotonic_quantiles(quantile_levels, raw_preds)[0]

        y_true = y[test_idx]
        for q, pred in zip(quantile_levels, preds, strict=True):
            losses[q].append(_pinball_loss(y_true, pred, q))
            hits[q].append(1.0 if y_true <= pred else 0.0)

    return EvaluationResult(
        n_examples=n,
        quantile_levels=quantile_levels,
        pinball_loss_by_quantile={q: float(np.mean(v)) for q, v in losses.items()},
        coverage_by_quantile={q: float(np.mean(v)) for q, v in hits.items()},
        raw_crossing_rate=float(np.mean(crossing_flags)) if crossing_flags else 0.0,
        small_n_caveat=n < _SMALL_N_THRESHOLD,
    )
