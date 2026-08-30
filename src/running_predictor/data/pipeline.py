"""Builds TrainingExample rows by joining garmin-running-data's activities +
prescribed workouts with weather-context's historical weather.

HR construct-validity note (see docs/modeling.md): actual_avg_hr is realized post-run
information — mechanically entangled with the distance actually covered under a fixed
duration, not an independent input. It is carried on TrainingExample for diagnostics
only. It is never used as a stand-in for a pre-run target HR; that would make
actual_proxy rows artificially easy to predict in a way that doesn't generalize to a
real forward prediction query, which only ever supplies an *intended* target, never a
realized one. features.py enforces this by only ever reading prescribed_target_hr_*.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from garmin_running_data.joined import activities_with_prescribed_workouts
from garmin_running_data.models import Activity, ActivitySample, PrescribedWorkout
from garmin_running_data.storage import Storage
from weather_context import WeatherObservation
from weather_context import historical as weather_historical
from weather_context.config import Settings as WeatherSettings

from running_predictor.config import get_settings

logger = logging.getLogger(__name__)

WeatherLookup = Callable[[float, float, datetime], WeatherObservation]


def default_weather_lookup(lat: float, lon: float, timestamp: datetime) -> WeatherObservation:
    """Pins weather-context's cache to *this repo's configured* weather_data_dir
    (see config.py) rather than letting weather_context.historical() resolve its own
    DATA_DIR from cwd — which would collide with this repo's own DATA_DIR when both
    are read from the same process/cwd."""
    weather_settings = WeatherSettings(data_dir=get_settings().weather_data_dir)
    return weather_historical(lat, lon, timestamp, settings=weather_settings)


@dataclass
class TrainingExample:
    activity_id: str
    start_time: datetime
    actual_duration_s: float
    actual_distance_m: float
    actual_avg_hr: int | None  # diagnostics only — see module docstring
    prescribed_duration_s: float | None
    prescribed_distance_m: float | None
    prescribed_target_hr_low: float | None
    prescribed_target_hr_high: float | None
    is_interval_workout: bool
    fidelity: str  # "prescribed" | "actual_proxy"
    weather: WeatherObservation | None
    weather_missing: bool
    # Total positive elevation change (meters) across the activity's own recorded
    # samples — a real point-by-point feature (samples were already being loaded
    # per activity just to find a GPS fix, then discarded; see _elevation_gain_m).
    # None if the activity has fewer than 2 real elevation readings (e.g. a
    # treadmill run, or a device without a barometric altimeter — confirmed a real,
    # non-rare case via live data: ~1 in 8 sampled activities had zero elevation
    # coverage, not a hypothetical edge case).
    elevation_gain_m: float | None


def _load_samples(storage: Storage, activity_id: str) -> list[ActivitySample]:
    df = storage.read_samples(activity_id)
    if df.is_empty():
        return []
    return [ActivitySample(**row) for row in df.iter_rows(named=True)]


def _first_gps_fix(samples: list[ActivitySample]) -> tuple[float, float] | None:
    for s in samples:
        if s.lat is not None and s.lon is not None:
            return s.lat, s.lon
    return None


def _elevation_gain_m(samples: list[ActivitySample]) -> float | None:
    """Total positive elevation change (meters) between consecutive real elevation
    readings, in recorded order — a simple, real point-by-point signal directly
    relevant to achievable pace under a fixed effort/HR target (hillier terrain
    means slower pace for the same effort), previously unused despite samples
    already being loaded per activity. None if fewer than 2 real readings exist,
    not 0.0 — a genuinely flat run and a run with no elevation data at all are
    different facts, handled via the standard *_known indicator pattern in
    features.py, not conflated here."""
    elevations = [s.elevation_m for s in samples if s.elevation_m is not None]
    if len(elevations) < 2:
        return None
    return sum(max(0.0, b - a) for a, b in zip(elevations[:-1], elevations[1:], strict=True))


def _hr_target_from_workout(workout: PrescribedWorkout) -> tuple[float | None, float | None]:
    for step in workout.steps:
        if step.target_type in ("heart_rate_zone", "heart_rate_point"):
            return step.target_low, step.target_high
    return None, None


def _has_interval_steps(workout: PrescribedWorkout) -> bool:
    return any(step.step_type == "repeat" for step in workout.steps)


def build_training_example(
    activity: Activity,
    samples: list[ActivitySample],
    workout: PrescribedWorkout | None,
    weather_lookup: WeatherLookup,
) -> TrainingExample | None:
    if activity.activity_type != "running":
        return None

    gps_fix = _first_gps_fix(samples)
    if gps_fix is None:
        return None

    lat, lon = gps_fix
    weather: WeatherObservation | None
    weather_missing: bool
    try:
        weather = weather_lookup(lat, lon, activity.start_time)
        weather_missing = False
    except Exception as e:
        # Weather is explicitly best-effort (weather_missing exists for exactly this)
        # — a transient network failure (timeout, DNS, etc.) or Open-Meteo having no
        # data for that hour (ValueError) shouldn't lose an otherwise-good example, and
        # with hundreds of live calls across a real backfill, transient failures are
        # expected, not exceptional.
        logger.warning("Weather lookup failed for activity %s: %s", activity.activity_id, e)
        weather = None
        weather_missing = True

    elevation_gain_m = _elevation_gain_m(samples)

    usable_prescription = workout is not None and workout.estimated_duration_s is not None
    if usable_prescription:
        assert workout is not None
        target_low, target_high = _hr_target_from_workout(workout)
        return TrainingExample(
            activity_id=activity.activity_id,
            start_time=activity.start_time,
            actual_duration_s=activity.duration_s,
            actual_distance_m=activity.distance_m,
            actual_avg_hr=activity.avg_hr,
            prescribed_duration_s=workout.estimated_duration_s,
            prescribed_distance_m=workout.estimated_distance_m,
            prescribed_target_hr_low=target_low,
            prescribed_target_hr_high=target_high,
            is_interval_workout=_has_interval_steps(workout),
            fidelity="prescribed",
            elevation_gain_m=elevation_gain_m,
            weather=weather,
            weather_missing=weather_missing,
        )

    return TrainingExample(
        activity_id=activity.activity_id,
        start_time=activity.start_time,
        actual_duration_s=activity.duration_s,
        actual_distance_m=activity.distance_m,
        actual_avg_hr=activity.avg_hr,
        prescribed_duration_s=None,
        prescribed_distance_m=None,
        prescribed_target_hr_low=None,
        prescribed_target_hr_high=None,
        is_interval_workout=False,
        fidelity="actual_proxy",
        elevation_gain_m=elevation_gain_m,
        weather=weather,
        weather_missing=weather_missing,
    )


def build_training_examples(
    storage: Storage, weather_lookup: WeatherLookup = default_weather_lookup
) -> list[TrainingExample]:
    examples = []
    for activity, workout in activities_with_prescribed_workouts(storage):
        samples = _load_samples(storage, activity.activity_id)
        example = build_training_example(activity, samples, workout, weather_lookup)
        if example is not None:
            examples.append(example)
    return examples
