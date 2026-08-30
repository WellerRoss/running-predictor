from datetime import datetime, timedelta

from weather_context import WeatherObservation

from running_predictor.data.features import (
    build_feature_dict,
    build_feature_matrix,
    recent_fitness_proxy,
)
from running_predictor.data.pipeline import TrainingExample


def _weather(temp_c=25.0, heat_index_c=27.0):
    return WeatherObservation(
        timestamp=datetime(2026, 8, 13, 7, 0),
        lat=29.5,
        lon=-95.5,
        temp_c=temp_c,
        dewpoint_c=20.0,
        humidity_pct=60.0,
        heat_index_c=heat_index_c,
        wind_speed_ms=1.0,
        precip_mm=0.0,
        is_forecast=False,
    )


def _example(
    start_time=datetime(2026, 8, 13, 7, 0),
    fidelity="actual_proxy",
    actual_avg_hr=190,
    prescribed_target_hr_low=None,
    prescribed_target_hr_high=None,
    actual_duration_s=2500.0,
    actual_distance_m=5000.0,
    prescribed_duration_s=None,
    prescribed_distance_m=None,
    is_interval_workout=False,
    elevation_gain_m=None,
):
    return TrainingExample(
        activity_id="a1",
        start_time=start_time,
        actual_duration_s=actual_duration_s,
        actual_distance_m=actual_distance_m,
        actual_avg_hr=actual_avg_hr,
        prescribed_duration_s=prescribed_duration_s,
        prescribed_distance_m=prescribed_distance_m,
        prescribed_target_hr_low=prescribed_target_hr_low,
        prescribed_target_hr_high=prescribed_target_hr_high,
        is_interval_workout=is_interval_workout,
        fidelity=fidelity,
        elevation_gain_m=elevation_gain_m,
        weather=_weather(),
        weather_missing=False,
    )


def test_actual_proxy_never_leaks_avg_hr_into_target_hr_feature():
    # A large actual_avg_hr on an actual_proxy example must never become the
    # target_hr_mid feature — that would be using post-run realized data as if it were
    # a known pre-run target, which doesn't generalize to real prediction queries.
    example = _example(fidelity="actual_proxy", actual_avg_hr=210, prescribed_target_hr_low=None)

    features = build_feature_dict(example, earlier_examples=[])

    assert features["target_hr_known"] == 0.0
    assert features["target_hr_mid"] != 210.0
    assert features["target_hr_mid"] == 0.0


def test_prescribed_fidelity_uses_real_target_hr():
    example = _example(
        fidelity="prescribed", prescribed_target_hr_low=180.0, prescribed_target_hr_high=190.0
    )

    features = build_feature_dict(example, earlier_examples=[])

    assert features["target_hr_known"] == 1.0
    assert features["target_hr_mid"] == 185.0


def test_duration_given_uses_prescribed_duration_when_available():
    example = _example(
        fidelity="prescribed", prescribed_duration_s=2520.0, actual_duration_s=2740.0
    )

    features = build_feature_dict(example, earlier_examples=[], given="duration")

    assert features["duration_s"] == 2520.0


def test_duration_given_falls_back_to_actual_when_proxy():
    example = _example(fidelity="actual_proxy", actual_duration_s=2740.0)

    features = build_feature_dict(example, earlier_examples=[], given="duration")

    assert features["duration_s"] == 2740.0


def test_distance_given_uses_actual_distance_for_proxy():
    example = _example(fidelity="actual_proxy", actual_distance_m=5000.0)

    features = build_feature_dict(example, earlier_examples=[], given="distance")

    assert features["distance_m"] == 5000.0


def test_recent_fitness_proxy_averages_pace_within_window():
    base = datetime(2026, 8, 13, 7, 0)
    earlier = [
        _example(
            start_time=base - timedelta(days=5), actual_distance_m=5000.0, actual_duration_s=2500.0
        ),
        _example(
            start_time=base - timedelta(days=10), actual_distance_m=4000.0, actual_duration_s=2000.0
        ),
    ]
    example = _example(start_time=base)

    pace = recent_fitness_proxy(example, earlier)

    assert pace == 2.0  # both examples have identical 2.0 m/s pace


def test_recent_fitness_proxy_excludes_examples_outside_window():
    base = datetime(2026, 8, 13, 7, 0)
    too_old = [
        _example(start_time=base - timedelta(days=40), actual_distance_m=1.0, actual_duration_s=1.0)
    ]
    example = _example(start_time=base)

    assert recent_fitness_proxy(example, too_old) is None


def test_recent_fitness_proxy_excludes_future_examples_even_if_passed():
    # Guards the leakage-safety contract documented on recent_fitness_proxy: even if a
    # caller mistakenly passes a "future" example, it must not be used.
    base = datetime(2026, 8, 13, 7, 0)
    future = [
        _example(start_time=base + timedelta(days=1), actual_distance_m=1.0, actual_duration_s=1.0)
    ]
    example = _example(start_time=base)

    assert recent_fitness_proxy(example, future) is None


def test_build_feature_matrix_is_leakage_safe_over_a_sorted_sequence():
    base = datetime(2026, 8, 1, 7, 0)
    examples = [
        _example(start_time=base, actual_distance_m=5000.0, actual_duration_s=2500.0),
        _example(
            start_time=base + timedelta(days=1), actual_distance_m=6000.0, actual_duration_s=3000.0
        ),
        _example(
            start_time=base + timedelta(days=2), actual_distance_m=7000.0, actual_duration_s=3500.0
        ),
    ]

    X, y = build_feature_matrix(examples, given="duration")

    assert X.shape == (3, 10)
    assert y.shape == (3,)
    # First example has no earlier examples at all, so its fitness proxy is unknown.
    fitness_idx = 6  # position of "recent_fitness_proxy" in FEATURE_NAMES_BY_GIVEN["duration"]
    known_idx = 7
    assert X[0, known_idx] == 0.0
    assert X[1, known_idx] == 1.0
    assert X[1, fitness_idx] == 2.0
