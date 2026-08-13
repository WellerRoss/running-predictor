"""Step-up model: a separate linear quantile regression per requested level, via
statsmodels' well-tested QuantReg rather than a hand-rolled pinball-loss optimizer.
Lets predicted spread vary with the features (e.g. wider bands on hot days), unlike the
baseline's fixed-shape residual shift.

Fitting each quantile level independently has no built-in guarantee against crossing
(p75 < p50 for some input) — a known, common failure mode at small n, not a rare edge
case. This model does NOT correct for it; predict.py applies
models.monotonic.enforce_monotonic_quantiles uniformly to any model's output at the one
choke point both predict_distance and predict_duration flow through.
"""

import numpy as np
import statsmodels.api as sm


class QuantileRegressionModel:
    def __init__(self) -> None:
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileRegressionModel":
        self._X = X
        self._y = y
        return self

    def predict_quantiles(self, X: np.ndarray, quantiles: list[float]) -> np.ndarray:
        if self._X is None or self._y is None:
            raise RuntimeError("QuantileRegressionModel must be fit before predicting")
        train_design = sm.add_constant(self._X, has_constant="add")
        predict_design = sm.add_constant(X, has_constant="add")

        columns = []
        for q in quantiles:
            result = sm.QuantReg(self._y, train_design).fit(q=q)
            columns.append(predict_design @ result.params)
        return np.column_stack(columns)
