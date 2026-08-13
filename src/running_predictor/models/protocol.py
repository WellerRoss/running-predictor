"""The model interface every prediction model conforms to.

Deliberately array-in/array-out (not TrainingExample-aware) so any future model —
including a later mechanistic simulator wrapped to emit quantiles — can conform without
knowing running_predictor's domain schema. features.py owns the domain-aware
translation to/from these plain arrays.
"""

from typing import Protocol

import numpy as np


class PredictionModel(Protocol):
    def fit(self, X: np.ndarray, y: np.ndarray) -> "PredictionModel": ...

    def predict_quantiles(self, X: np.ndarray, quantiles: list[float]) -> np.ndarray:
        """Returns shape (n_samples, len(quantiles)). Raw output may have crossing
        quantiles (see models/monotonic.py) — callers needing a monotonic guarantee
        must apply enforce_monotonic_quantiles themselves; this Protocol makes no such
        guarantee on its own."""
        ...
