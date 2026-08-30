from datetime import date, datetime
from pathlib import Path

from garmin_running_data.models import Activity, ActivitySample, PrescribedWorkout, WorkoutStep
from garmin_running_data.storage import Storage
from weather_context import WeatherObservation

from running_predictor.data.pipeline import build_training_example, build_training_examples


def _activity(activity_type="running", duration_s=2500.0, distance_m=5000.0, avg_hr=150):
    return Activity(
        activity_id="a1",
        start_time=datetime(2026, 8, 13, 7, 0),
        activity_type=activity_type,
        duration_s=duration_s,
        distance_m=distance_m,
        avg_hr=avg_hr,
        raw_fit_path="raw/a1.fit",
    )


def _samples_with_gps():
    return [
        ActivitySample(activity_id="a1", timestamp=datetime(2026, 8, 13, 7, 0), lat=None, lon=None),
        ActivitySample(
            activity_id="a1", timestamp=datetime(2026, 8, 13, 7, 1), lat=29.5, lon=-95.5
        ),
    ]


def _workout(duration_s=2520.0, hr_low=180.0, hr_high=190.0):
    steps = []
    if hr_low is not None:
        steps.append(
            WorkoutStep(
                step_order=1,
                step_type="main",
                end_condition="time",
                target_type="heart_rate_point",
                target_low=hr_low,
                target_high=hr_high,
            )
        )
    return PrescribedWorkout(
        workout_id="w1",
        scheduled_date=date(2026, 8, 13),
        pulled_date=date(2026, 8, 13),
        workout_name="Threshold",
        sport_type="running",
        estimated_duration_s=duration_s,
        source="coach_adaptive",
        steps=steps,
        raw_json_path="raw/w1.json",
    )


def _weather_ok(lat, lon, timestamp):
    return WeatherObservation(
        timestamp=timestamp,
        lat=lat,
        lon=lon,
        temp_c=28.0,
        dewpoint_c=22.0,
        humidity_pct=70.0,
        heat_index_c=32.0,
        wind_speed_ms=2.0,
        precip_mm=0.0,
        is_forecast=False,
    )


def _weather_missing(lat, lon, timestamp):
    raise ValueError("no data for this hour")


def test_matched_workout_yields_prescribed_fidelity():
    example = build_training_example(_activity(), _samples_with_gps(), _workout(), _weather_ok)

    assert example is not None
    assert example.fidelity == "prescribed"
    assert example.prescribed_duration_s == 2520.0
    assert example.prescribed_target_hr_low == 180.0
    assert example.prescribed_target_hr_high == 190.0


def test_unmatched_activity_yields_actual_proxy_fidelity():
    example = build_training_example(_activity(), _samples_with_gps(), None, _weather_ok)

    assert example is not None
    assert example.fidelity == "actual_proxy"
    assert example.prescribed_duration_s is None
    assert example.prescribed_target_hr_low is None
    # actual_avg_hr is carried for diagnostics but must never leak into a
    # prescribed_target_hr_* field.
    assert example.actual_avg_hr == 150


def test_matched_workout_without_duration_falls_back_to_actual_proxy():
    workout = _workout(duration_s=None)
    example = build_training_example(_activity(), _samples_with_gps(), workout, _weather_ok)

    assert example is not None
    assert example.fidelity == "actual_proxy"


def test_weather_lookup_failure_sets_missing_flag_not_dropped():
    example = build_training_example(_activity(), _samples_with_gps(), _workout(), _weather_missing)

    assert example is not None
    assert example.weather is None
    assert example.weather_missing is True


def test_activity_without_gps_is_skipped():
    no_gps_samples = [
        ActivitySample(activity_id="a1", timestamp=datetime(2026, 8, 13, 7, 0), lat=None, lon=None)
    ]
    example = build_training_example(_activity(), no_gps_samples, _workout(), _weather_ok)

    assert example is None


def test_non_running_activity_is_skipped():
    example = build_training_example(
        _activity(activity_type="cycling"), _samples_with_gps(), None, _weather_ok
    )

    assert example is None


def test_interval_workout_flag_set_from_repeat_step():
    workout = _workout()
    workout.steps.append(
        WorkoutStep(
            step_order=2, step_type="repeat", end_condition="iterations", repeat_iterations=3
        )
    )
    example = build_training_example(_activity(), _samples_with_gps(), workout, _weather_ok)

    assert example is not None
    assert example.is_interval_workout is True


def _storage(tmp_path: Path) -> Storage:
    return Storage(tmp_path / "activities.db", tmp_path / "samples")


def test_build_training_examples_end_to_end(tmp_path):
    storage = _storage(tmp_path)
    storage.save_activity(_activity(), _samples_with_gps())
    storage.save_prescribed_workout(_workout())

    examples = build_training_examples(storage, weather_lookup=_weather_ok)

    assert len(examples) == 1
    assert examples[0].fidelity == "prescribed"


def _samples_with_elevation(elevations):
    return [
        ActivitySample(
            activity_id="a1",
            timestamp=datetime(2026, 8, 13, 7, i),
            lat=29.5,
            lon=-95.5,
            elevation_m=e,
        )
        for i, e in enumerate(elevations)
    ]


def test_elevation_gain_sums_only_positive_deltas():
    example = build_training_example(
        _activity(), _samples_with_elevation([10.0, 15.0, 12.0, 20.0]), _workout(), _weather_ok
    )

    assert example is not None
    # +5 (10->15), -3 ignored (15->12), +8 (12->20) -> 13.0 total gain.
    assert example.elevation_gain_m == 13.0


def test_elevation_gain_is_none_not_zero_when_data_is_missing():
    # A treadmill run (or a device without a barometric altimeter) has no real
    # elevation readings — that's a different fact from "a genuinely flat run,"
    # and must not be silently conflated with 0.0 gain.
    example = build_training_example(_activity(), _samples_with_gps(), _workout(), _weather_ok)

    assert example is not None
    assert example.elevation_gain_m is None


def test_elevation_gain_is_none_with_only_one_real_reading():
    samples = _samples_with_elevation([10.0]) + [
        ActivitySample(activity_id="a1", timestamp=datetime(2026, 8, 13, 7, 1), lat=29.5, lon=-95.5)
    ]
    example = build_training_example(_activity(), samples, _workout(), _weather_ok)

    assert example is not None
    assert example.elevation_gain_m is None
