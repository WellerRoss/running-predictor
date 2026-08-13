"""Fixes quantile crossing (p75 < p50 etc.), a known, common failure mode of
independently-fit quantile regressions (see models/quantile_regression.py). Applied
uniformly to any model's raw predict_quantiles output at the single choke point in
predict.py, rather than duplicated per-model.
"""

import numpy as np


def enforce_monotonic_quantiles(levels: list[float], predictions: np.ndarray) -> np.ndarray:
    """Sorts `levels` ascending and rearranges each row's predicted values into
    non-decreasing order to match — the standard "quantile rearrangement" fix
    (Chernozhukov, Fernández-Val & Galichon, 2010): sorting a set of quantile
    predictions into monotonic order is itself a valid estimator of the true quantile
    function, not just a cosmetic patch. `predictions` has shape
    (n_samples, len(levels)), columns aligned to `levels` as given (not required to
    already be sorted)."""
    order = np.argsort(levels)
    sorted_predictions = predictions[:, order]
    return np.sort(sorted_predictions, axis=1)
