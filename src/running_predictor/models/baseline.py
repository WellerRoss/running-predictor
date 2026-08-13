"""Small-n-appropriate baseline: OLS point prediction + empirical residual quantiles.

A direct pinball-loss quantile fit is unstable at the dataset sizes this project
expects even after backfill (dozens to low hundreds of rows) — fitting one mean model
and shifting by the empirical distribution of its residuals is the standard approach at
this scale. This assumes homoscedastic residuals (spread constant regardless of the
predicted value) — a real simplification, documented here and in docs/modeling.md, not
addressed until the step-up model (quantile_regression.py).
"""

import numpy as np


class LinearResidualQuantileModel:
    def __init__(self) -> None:
        self._coef: np.ndarray | None = None
        self._residuals: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearResidualQuantileModel":
        design = np.column_stack([np.ones(len(X)), X])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        self._coef = coef
        self._residuals = y - design @ coef
        return self

    def predict_quantiles(self, X: np.ndarray, quantiles: list[float]) -> np.ndarray:
        if self._coef is None or self._residuals is None:
            raise RuntimeError("LinearResidualQuantileModel must be fit before predicting")
        design = np.column_stack([np.ones(len(X)), X])
        point = design @ self._coef
        # Empirical quantiles of a fixed sample are monotonic in q by construction
        # (sorted-order interpolation), so this output never needs the crossing fix —
        # unlike quantile_regression.py's independently-fit models.
        residual_quantiles = np.quantile(self._residuals, quantiles)
        return point[:, None] + residual_quantiles[None, :]
