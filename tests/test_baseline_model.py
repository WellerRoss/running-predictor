import numpy as np

from running_predictor.models.baseline import LinearResidualQuantileModel


def test_quantiles_are_monotonic_and_bracket_a_linear_relationship():
    rng = np.random.default_rng(42)
    X = rng.uniform(10, 60, size=200).reshape(-1, 1)
    noise = rng.normal(0, 2, size=200)
    y = 2.0 * X[:, 0] + 10.0 + noise

    model = LinearResidualQuantileModel().fit(X, y)
    preds = model.predict_quantiles(np.array([[30.0], [45.0]]), [0.1, 0.5, 0.9])

    assert preds.shape == (2, 3)
    for row in preds:
        assert row[0] <= row[1] <= row[2]
    # Point (median-ish) prediction should be in the right ballpark of the true line.
    assert abs(preds[0, 1] - (2.0 * 30.0 + 10.0)) < 5.0


def test_predicting_before_fit_raises():
    model = LinearResidualQuantileModel()
    try:
        model.predict_quantiles(np.array([[1.0]]), [0.5])
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
