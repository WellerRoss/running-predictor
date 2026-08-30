from datetime import datetime
from pathlib import Path

from weather_context import WeatherObservation

from running_predictor.data.pipeline import TrainingExample
from running_predictor.models.baseline import LinearResidualQuantileModel
from running_predictor.storage import (
    load_model,
    load_training_examples,
    save_model,
    save_training_examples,
)


def _example(weather=None, weather_missing=False, elevation_gain_m=None):
    return TrainingExample(
        activity_id="a1",
        start_time=datetime(2026, 8, 13, 7, 0),
        actual_duration_s=2500.0,
        actual_distance_m=5000.0,
        actual_avg_hr=150,
        prescribed_duration_s=2520.0,
        prescribed_distance_m=None,
        prescribed_target_hr_low=180.0,
        prescribed_target_hr_high=190.0,
        is_interval_workout=True,
        fidelity="prescribed",
        elevation_gain_m=elevation_gain_m,
        weather=weather,
        weather_missing=weather_missing,
    )


def _weather():
    return WeatherObservation(
        timestamp=datetime(2026, 8, 13, 7, 0),
        lat=29.5,
        lon=-95.5,
        temp_c=28.0,
        dewpoint_c=22.0,
        humidity_pct=70.0,
        heat_index_c=32.0,
        wind_speed_ms=2.0,
        precip_mm=0.0,
        is_forecast=False,
    )


def test_training_examples_round_trip_with_weather(tmp_path: Path):
    path = tmp_path / "examples.parquet"
    examples = [_example(weather=_weather())]

    save_training_examples(examples, path)
    loaded = load_training_examples(path)

    assert len(loaded) == 1
    assert loaded[0].activity_id == "a1"
    assert loaded[0].weather is not None
    assert loaded[0].weather.temp_c == 28.0
    assert loaded[0].fidelity == "prescribed"


def test_training_examples_round_trip_with_missing_weather(tmp_path: Path):
    path = tmp_path / "examples.parquet"
    examples = [_example(weather=None, weather_missing=True)]

    save_training_examples(examples, path)
    loaded = load_training_examples(path)

    assert loaded[0].weather is None
    assert loaded[0].weather_missing is True


def test_load_training_examples_missing_file_returns_empty(tmp_path: Path):
    assert load_training_examples(tmp_path / "does-not-exist.parquet") == []


def test_save_handles_a_late_real_value_after_many_none_rows(tmp_path: Path):
    # Regression test: real prescribed-workout matches are sparse (see
    # docs/modeling.md), so a real dataset can easily have 100+ actual_proxy rows
    # (prescribed_duration_s=None) before the first prescribed-fidelity row appears.
    # Polars' default schema inference only samples the first 100 rows, which used to
    # crash on the first later row with a real float value.
    path = tmp_path / "examples.parquet"
    proxy_examples = [
        TrainingExample(
            activity_id=f"a{i}",
            start_time=datetime(2026, 1, 1, 7, 0),
            actual_duration_s=2500.0,
            actual_distance_m=5000.0,
            actual_avg_hr=150,
            prescribed_duration_s=None,
            prescribed_distance_m=None,
            prescribed_target_hr_low=None,
            prescribed_target_hr_high=None,
            is_interval_workout=False,
            fidelity="actual_proxy",
            elevation_gain_m=None,
            weather=None,
            weather_missing=True,
        )
        for i in range(150)
    ]
    examples = proxy_examples + [_example(weather=_weather())]

    save_training_examples(examples, path)
    loaded = load_training_examples(path)

    assert len(loaded) == 151
    prescribed = [e for e in loaded if e.fidelity == "prescribed"]
    assert len(prescribed) == 1
    assert prescribed[0].prescribed_duration_s == 2520.0


def test_model_round_trips_through_pickle(tmp_path: Path):
    import numpy as np

    path = tmp_path / "model.pkl"
    model = LinearResidualQuantileModel().fit(
        np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 3.0])
    )

    save_model(model, path)
    loaded = load_model(path)

    preds = loaded.predict_quantiles(np.array([[2.0]]), [0.5])
    assert preds.shape == (1, 1)
