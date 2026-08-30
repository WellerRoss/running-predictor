"""Persists the (network-bound, slow-to-rebuild) training-examples cache and trained
model artifacts under DATA_DIR. Pickle for models is a pragmatic choice for a
single-user local project — not meant to be a portable/cross-version format."""

import pickle
from pathlib import Path

import polars as pl
from weather_context import WeatherObservation

from running_predictor.data.pipeline import TrainingExample
from running_predictor.models.protocol import PredictionModel


def _to_row(example: TrainingExample) -> dict:
    w = example.weather
    return {
        "activity_id": example.activity_id,
        "start_time": example.start_time,
        "actual_duration_s": example.actual_duration_s,
        "actual_distance_m": example.actual_distance_m,
        "actual_avg_hr": example.actual_avg_hr,
        "prescribed_duration_s": example.prescribed_duration_s,
        "prescribed_distance_m": example.prescribed_distance_m,
        "prescribed_target_hr_low": example.prescribed_target_hr_low,
        "prescribed_target_hr_high": example.prescribed_target_hr_high,
        "is_interval_workout": example.is_interval_workout,
        "fidelity": example.fidelity,
        "elevation_gain_m": example.elevation_gain_m,
        "weather_missing": example.weather_missing,
        "weather_lat": w.lat if w else None,
        "weather_lon": w.lon if w else None,
        "weather_temp_c": w.temp_c if w else None,
        "weather_dewpoint_c": w.dewpoint_c if w else None,
        "weather_humidity_pct": w.humidity_pct if w else None,
        "weather_heat_index_c": w.heat_index_c if w else None,
        "weather_wind_speed_ms": w.wind_speed_ms if w else None,
        "weather_precip_mm": w.precip_mm if w else None,
    }


def _from_row(row: dict) -> TrainingExample:
    weather = None
    if not row["weather_missing"] and row["weather_temp_c"] is not None:
        weather = WeatherObservation(
            timestamp=row["start_time"],
            lat=row["weather_lat"],
            lon=row["weather_lon"],
            temp_c=row["weather_temp_c"],
            dewpoint_c=row["weather_dewpoint_c"],
            humidity_pct=row["weather_humidity_pct"],
            heat_index_c=row["weather_heat_index_c"],
            wind_speed_ms=row["weather_wind_speed_ms"],
            precip_mm=row["weather_precip_mm"],
            is_forecast=False,
        )
    return TrainingExample(
        activity_id=row["activity_id"],
        start_time=row["start_time"],
        actual_duration_s=row["actual_duration_s"],
        actual_distance_m=row["actual_distance_m"],
        actual_avg_hr=row["actual_avg_hr"],
        prescribed_duration_s=row["prescribed_duration_s"],
        prescribed_distance_m=row["prescribed_distance_m"],
        prescribed_target_hr_low=row["prescribed_target_hr_low"],
        prescribed_target_hr_high=row["prescribed_target_hr_high"],
        is_interval_workout=row["is_interval_workout"],
        fidelity=row["fidelity"],
        elevation_gain_m=row.get("elevation_gain_m"),
        weather=weather,
        weather_missing=row["weather_missing"],
    )


def save_training_examples(examples: list[TrainingExample], path: Path) -> None:
    rows = [_to_row(e) for e in examples]
    # Most rows have prescribed_* fields as None (real prescribed-workout matches are
    # sparse — see docs/modeling.md) — polars' default schema inference only samples
    # the first 100 rows, so a dataset where none of those happen to have a real match
    # yet infers the wrong dtype and errors out once a later row does. Scan everything.
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(path)


def load_training_examples(path: Path) -> list[TrainingExample]:
    if not path.exists():
        return []
    df = pl.read_parquet(path)
    if df.is_empty():
        return []
    examples = [_from_row(row) for row in df.iter_rows(named=True)]
    examples.sort(key=lambda e: e.start_time)
    return examples


def save_model(model: PredictionModel, path: Path) -> None:
    with path.open("wb") as f:
        pickle.dump(model, f)


def load_model(path: Path) -> PredictionModel:
    with path.open("rb") as f:
        return pickle.load(f)
