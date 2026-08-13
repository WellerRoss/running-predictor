import numpy as np

from running_predictor.predict import DEFAULT_QUANTILES, predict_distance, predict_duration


class _CrossingModel:
    """Deliberately returns crossing quantiles (p75 < p50) to verify predict.py
    applies the monotonic correction rather than passing raw model output through."""

    def fit(self, X, y):
        return self

    def predict_quantiles(self, X, quantiles):
        # quantiles = [0.1, 0.25, 0.5, 0.75, 0.9] by default; deliberately scramble.
        raw = {0.1: 4000.0, 0.25: 4500.0, 0.5: 6000.0, 0.75: 5000.0, 0.9: 7000.0}
        return np.array([[raw[q] for q in quantiles]])


def test_predict_distance_corrects_crossing_quantiles():
    result = predict_distance(45.0, model=_CrossingModel())

    values = [result.quantiles[q] for q in DEFAULT_QUANTILES]
    assert values == sorted(values)


def test_conservative_estimate_is_the_high_quantile():
    result = predict_distance(45.0, model=_CrossingModel())

    assert result.conservative_estimate == result.quantiles[0.9]
    assert result.conservative_estimate >= result.point_estimate


def test_predict_duration_conservative_estimate_is_high_quantile():
    result = predict_duration(5000.0, model=_CrossingModel())

    assert result.conservative_estimate == result.quantiles[0.9]
    assert result.point_estimate == result.quantiles[0.5]


def test_fidelity_note_reflects_target_hr_presence():
    with_hr = predict_distance(45.0, target_hr=150, model=_CrossingModel())
    without_hr = predict_distance(45.0, model=_CrossingModel())

    assert "target HR" in with_hr.fidelity_note
    assert "no target HR" in without_hr.fidelity_note


def test_quantile_dict_keys_match_requested_levels():
    result = predict_distance(45.0, model=_CrossingModel())

    assert set(result.quantiles.keys()) == set(DEFAULT_QUANTILES)
