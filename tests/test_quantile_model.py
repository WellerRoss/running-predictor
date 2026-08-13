import numpy as np

from running_predictor.models.quantile_regression import QuantileRegressionModel


def test_fits_and_predicts_shape():
    rng = np.random.default_rng(7)
    X = rng.uniform(10, 60, size=100).reshape(-1, 1)
    y = 2.0 * X[:, 0] + 10.0 + rng.normal(0, 2, size=100)

    model = QuantileRegressionModel().fit(X, y)
    preds = model.predict_quantiles(np.array([[30.0]]), [0.1, 0.5, 0.9])

    assert preds.shape == (1, 3)


def test_predicted_spread_widens_when_variance_is_feature_dependent():
    # Synthetic data where noise scale grows with X — this is exactly the property
    # the baseline model (fixed-shape residual shift) can't capture but a quantile
    # regression, fit independently per level, can.
    rng = np.random.default_rng(11)
    X = rng.uniform(10, 60, size=400).reshape(-1, 1)
    noise = rng.normal(0, 1, size=400) * X[:, 0]
    y = 2.0 * X[:, 0] + noise

    model = QuantileRegressionModel().fit(X, y)
    low_x_spread = model.predict_quantiles(np.array([[12.0]]), [0.1, 0.9])
    high_x_spread = model.predict_quantiles(np.array([[58.0]]), [0.1, 0.9])

    low_width = low_x_spread[0, 1] - low_x_spread[0, 0]
    high_width = high_x_spread[0, 1] - high_x_spread[0, 0]
    assert high_width > low_width


def test_predicting_before_fit_raises():
    model = QuantileRegressionModel()
    try:
        model.predict_quantiles(np.array([[1.0]]), [0.5])
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
