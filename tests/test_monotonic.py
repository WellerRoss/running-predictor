import numpy as np

from running_predictor.models.monotonic import enforce_monotonic_quantiles


def test_crossing_quantiles_get_sorted_into_order():
    levels = [0.1, 0.5, 0.9]
    # Deliberately crossing: p50 (5.0) < p10 (6.0)... i.e. row is not monotonic.
    raw = np.array([[6.0, 5.0, 8.0]])

    corrected = enforce_monotonic_quantiles(levels, raw)

    assert corrected.shape == (1, 3)
    assert list(corrected[0]) == sorted(corrected[0])


def test_already_monotonic_rows_are_unchanged():
    levels = [0.1, 0.5, 0.9]
    raw = np.array([[1.0, 2.0, 3.0]])

    corrected = enforce_monotonic_quantiles(levels, raw)

    assert list(corrected[0]) == [1.0, 2.0, 3.0]


def test_columns_realigned_when_levels_passed_unsorted():
    levels = [0.9, 0.1, 0.5]
    raw = np.array([[3.0, 1.0, 2.0]])  # already correct once realigned to [0.1, 0.5, 0.9]

    corrected = enforce_monotonic_quantiles(levels, raw)

    assert list(corrected[0]) == [1.0, 2.0, 3.0]
