import numpy as np

from running_predictor.evaluation.validation import evaluate, expanding_window_splits
from running_predictor.models.baseline import LinearResidualQuantileModel


def test_expanding_window_splits_never_leak_future_into_train():
    splits = list(expanding_window_splits(10, min_train_size=3))

    assert len(splits) == 7
    for train_idx, test_idx in splits:
        assert all(i < test_idx for i in train_idx)
        assert train_idx == list(range(test_idx))


def test_evaluate_runs_end_to_end_and_reports_small_n_caveat():
    rng = np.random.default_rng(3)
    X = rng.uniform(10, 60, size=20).reshape(-1, 1)
    y = 2.0 * X[:, 0] + 10.0 + rng.normal(0, 1, size=20)

    result = evaluate(LinearResidualQuantileModel, X, y, [0.1, 0.5, 0.9], min_train_size=5)

    assert result.n_examples == 20
    assert result.small_n_caveat is True
    assert set(result.pinball_loss_by_quantile) == {0.1, 0.5, 0.9}
    assert set(result.coverage_by_quantile) == {0.1, 0.5, 0.9}
    assert 0.0 <= result.raw_crossing_rate <= 1.0
