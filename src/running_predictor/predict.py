"""Public prediction interface: predict_distance / predict_duration.

Both are thin, symmetric wrappers around one shared `_predict()` helper — the single
choke point where the monotonic-quantile correction (models/monotonic.py) is applied,
so it's never possible to add a new prediction entry point that forgets it.

`predict_duration` is not a rebuild of `predict_distance`: it's a second trained
PredictionModel instance with feature/target roles swapped (distance as the "given"
input, duration as the label), reusing features.py's `given="distance"` path unchanged.
This satisfies the original brainstorm's ask that the inverse query not require
rebuilding the system.

Conservative-estimate direction: pulls a HIGH quantile (default p90), not a low one.
The asymmetric-loss framing this project is built around is "coming home with
prescribed workout time still remaining is worse than finishing with time to spare" —
so the safe number to plan a route or a time budget around is one where the actual
value is *unlikely to exceed* it (a high quantile), not the median. See docs/modeling.md.

Weather: if not supplied, treated as unknown (matches the training pipeline's
weather_missing semantics) rather than silently auto-fetching a forecast — there is no
stored "home location" anywhere in this ecosystem yet to fetch a forecast for. Pass a
weather_context.WeatherObservation explicitly (e.g. via weather_context.forecast(lat,
lon, when)) if you want it factored in.
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from weather_context import WeatherObservation

from running_predictor.config import get_settings
from running_predictor.data.features import FEATURE_NAMES_BY_GIVEN, GivenKind
from running_predictor.models.monotonic import enforce_monotonic_quantiles
from running_predictor.models.protocol import PredictionModel
from running_predictor.storage import load_model

DEFAULT_QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
CONSERVATIVE_QUANTILE = 0.9
POINT_QUANTILE = 0.5


@dataclass
class DistancePrediction:
    quantiles: dict[float, float]  # meters
    point_estimate: float
    conservative_estimate: float
    inputs_echo: dict[str, float | str | None]
    fidelity_note: str


@dataclass
class DurationPrediction:
    quantiles: dict[float, float]  # seconds
    point_estimate: float
    conservative_estimate: float
    inputs_echo: dict[str, float | str | None]
    fidelity_note: str


def _feature_vector(
    given: GivenKind,
    given_value: float,
    target_hr: int | None,
    workout_type: str | None,
    weather: WeatherObservation | None,
) -> np.ndarray:
    values = {
        "duration_s": given_value,
        "distance_m": given_value,
        "target_hr_mid": float(target_hr) if target_hr is not None else 0.0,
        "target_hr_known": 1.0 if target_hr is not None else 0.0,
        "temp_c": weather.temp_c if weather is not None else 0.0,
        "heat_index_c": (
            weather.heat_index_c
            if (weather is not None and weather.heat_index_c is not None)
            else 0.0
        ),
        "is_interval_workout": 1.0 if workout_type == "interval" else 0.0,
        # Not available at single-query prediction time without a stored example
        # history to compute a trailing window from — left "unknown", same as any
        # other missing feature. A future enhancement could accept a precomputed
        # value.
        "recent_fitness_proxy": 0.0,
        "recent_fitness_known": 0.0,
        # Also left "unknown" at single-query prediction time — this interface has
        # no candidate route/course to compute a real elevation profile from for a
        # not-yet-run workout. Unlike recent_fitness_proxy, there's a plausible
        # future path to closing this gap (running-route-planner's own graph
        # already carries real edge lengths a route's elevation could be derived
        # from), not built yet.
        "elevation_gain_m": 0.0,
        "elevation_gain_known": 0.0,
    }
    feature_names = FEATURE_NAMES_BY_GIVEN[given]
    return np.array([[values[name] for name in feature_names]])


def _predict(
    given: GivenKind,
    given_value: float,
    target_hr: int | None,
    workout_type: str | None,
    weather: WeatherObservation | None,
    model: PredictionModel | None,
    quantiles: list[float],
) -> tuple[dict[float, float], dict[str, float | str | None]]:
    if POINT_QUANTILE not in quantiles or CONSERVATIVE_QUANTILE not in quantiles:
        raise ValueError(
            f"quantiles must include both {POINT_QUANTILE} and {CONSERVATIVE_QUANTILE}"
        )

    resolved_model = model
    if resolved_model is None:
        settings = get_settings()
        resolved_model = load_model(settings.models_dir / f"{given}_model.pkl")

    X = _feature_vector(given, given_value, target_hr, workout_type, weather)
    raw = resolved_model.predict_quantiles(X, quantiles)
    corrected = enforce_monotonic_quantiles(quantiles, raw)[0]
    quantile_dict = dict(zip(quantiles, (float(v) for v in corrected), strict=True))

    inputs_echo: dict[str, float | str | None] = {
        "given": given,
        "given_value": given_value,
        "target_hr": target_hr,
        "workout_type": workout_type,
        "weather_temp_c": weather.temp_c if weather is not None else None,
    }
    return quantile_dict, inputs_echo


def _fidelity_note(target_hr: int | None) -> str:
    if target_hr is not None:
        return "based on a supplied target HR — treated the same as a prescribed workout target"
    return "no target HR supplied — prediction relies on duration/weather features alone"


def predict_distance(
    duration_minutes: float,
    target_hr: int | None = None,
    workout_type: str | None = None,
    weather: WeatherObservation | None = None,
    when: datetime | None = None,
    model: PredictionModel | None = None,
    quantiles: list[float] = DEFAULT_QUANTILES,
) -> DistancePrediction:
    quantile_dict, inputs_echo = _predict(
        "duration", duration_minutes * 60.0, target_hr, workout_type, weather, model, quantiles
    )
    return DistancePrediction(
        quantiles=quantile_dict,
        point_estimate=quantile_dict[POINT_QUANTILE],
        conservative_estimate=quantile_dict[CONSERVATIVE_QUANTILE],
        inputs_echo=inputs_echo,
        fidelity_note=_fidelity_note(target_hr),
    )


def predict_duration(
    distance_m: float,
    target_hr: int | None = None,
    workout_type: str | None = None,
    weather: WeatherObservation | None = None,
    when: datetime | None = None,
    model: PredictionModel | None = None,
    quantiles: list[float] = DEFAULT_QUANTILES,
) -> DurationPrediction:
    quantile_dict, inputs_echo = _predict(
        "distance", distance_m, target_hr, workout_type, weather, model, quantiles
    )
    return DurationPrediction(
        quantiles=quantile_dict,
        point_estimate=quantile_dict[POINT_QUANTILE],
        conservative_estimate=quantile_dict[CONSERVATIVE_QUANTILE],
        inputs_echo=inputs_echo,
        fidelity_note=_fidelity_note(target_hr),
    )
