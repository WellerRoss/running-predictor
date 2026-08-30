"""Feature vector construction from TrainingExample rows.

MVP feature set (kept deliberately small — see docs/modeling.md for the cut list):
duration_s (or distance_m for the inverse "given" direction), target_hr_mid,
target_hr_known, temp_c, heat_index_c, is_interval_workout, recent_fitness_proxy,
recent_fitness_known, elevation_gain_m, elevation_gain_known.

HR construct-validity fix (user-flagged, see pipeline.py's module docstring):
target_hr_mid is populated ONLY from prescribed_target_hr_low/high — never backfilled
from actual_avg_hr. Missing values (target HR, the fitness proxy, and elevation gain)
are zero-imputed with a companion *_known boolean indicator, the standard simple
missing-value pattern, rather than silently substituting a non-comparable quantity.

elevation_gain_m, added 2026-08-30: real point-by-point data (per-sample
elevation_m, already loaded per activity via pipeline.py's _load_samples but
previously discarded after just finding a GPS fix) — total positive elevation
change across the activity, directly relevant to achievable pace under a fixed
effort/HR target. See pipeline.py's _elevation_gain_m for why missing (not 0.0)
is the correct default for activities without real elevation data (e.g. treadmill
runs) rather than treating "no data" as "flat.\""""

from datetime import timedelta
from typing import Literal

import numpy as np

from running_predictor.data.pipeline import TrainingExample

GivenKind = Literal["duration", "distance"]

FEATURE_NAMES_BY_GIVEN: dict[GivenKind, list[str]] = {
    "duration": [
        "duration_s",
        "target_hr_mid",
        "target_hr_known",
        "temp_c",
        "heat_index_c",
        "is_interval_workout",
        "recent_fitness_proxy",
        "recent_fitness_known",
        "elevation_gain_m",
        "elevation_gain_known",
    ],
    "distance": [
        "distance_m",
        "target_hr_mid",
        "target_hr_known",
        "temp_c",
        "heat_index_c",
        "is_interval_workout",
        "recent_fitness_proxy",
        "recent_fitness_known",
        "elevation_gain_m",
        "elevation_gain_known",
    ],
}

# Simplification (documented, not the literal "pace-at-a-given-HR" from the original
# brainstorm): recent fitness is approximated as trailing average pace (m/s) over
# strictly-earlier activities within the window, not HR-conditioned. A true pace-at-HR
# curve needs per-sample HR/pace fitting per activity — real complexity not justified
# for an MVP feature. Revisit if residuals show a fitness-trend pattern this proxy
# misses.
_FITNESS_WINDOW_DAYS = 28


def recent_fitness_proxy(
    example: TrainingExample, earlier_examples: list[TrainingExample]
) -> float | None:
    """Average pace (m/s) over strictly-earlier examples within the trailing window.
    `earlier_examples` must contain only examples the caller has already verified are
    earlier than `example` — this function does not re-check start_time ordering
    against `example` itself beyond the window cutoff, so passing future examples here
    would leak."""
    cutoff = example.start_time - timedelta(days=_FITNESS_WINDOW_DAYS)
    qualifying = [e for e in earlier_examples if cutoff <= e.start_time < example.start_time]
    paces = [
        e.actual_distance_m / e.actual_duration_s for e in qualifying if e.actual_duration_s > 0
    ]
    if not paces:
        return None
    return sum(paces) / len(paces)


def _target_hr(example: TrainingExample) -> tuple[float, float]:
    if (
        example.prescribed_target_hr_low is not None
        and example.prescribed_target_hr_high is not None
    ):
        mid = (example.prescribed_target_hr_low + example.prescribed_target_hr_high) / 2
        return mid, 1.0
    return 0.0, 0.0  # imputed placeholder; target_hr_known=0.0 marks it as not real


def build_feature_dict(
    example: TrainingExample,
    earlier_examples: list[TrainingExample],
    given: GivenKind = "duration",
) -> dict[str, float]:
    target_hr_mid, target_hr_known = _target_hr(example)

    temp_c = example.weather.temp_c if example.weather is not None else 0.0
    heat_index_c = (
        example.weather.heat_index_c
        if (example.weather is not None and example.weather.heat_index_c is not None)
        else 0.0
    )

    fitness = recent_fitness_proxy(example, earlier_examples)
    recent_fitness_known = 0.0 if fitness is None else 1.0
    recent_fitness_value = 0.0 if fitness is None else fitness

    elevation_gain_known = 0.0 if example.elevation_gain_m is None else 1.0
    elevation_gain_value = 0.0 if example.elevation_gain_m is None else example.elevation_gain_m

    features = {
        "target_hr_mid": target_hr_mid,
        "target_hr_known": target_hr_known,
        "temp_c": temp_c,
        "heat_index_c": heat_index_c,
        "is_interval_workout": 1.0 if example.is_interval_workout else 0.0,
        "recent_fitness_proxy": recent_fitness_value,
        "recent_fitness_known": recent_fitness_known,
        "elevation_gain_m": elevation_gain_value,
        "elevation_gain_known": elevation_gain_known,
    }

    if given == "duration":
        duration_s = (
            example.prescribed_duration_s
            if (example.fidelity == "prescribed" and example.prescribed_duration_s is not None)
            else example.actual_duration_s
        )
        features["duration_s"] = duration_s
    else:
        distance_m = (
            example.prescribed_distance_m
            if (example.fidelity == "prescribed" and example.prescribed_distance_m is not None)
            else example.actual_distance_m
        )
        features["distance_m"] = distance_m

    return features


def build_feature_matrix(
    examples: list[TrainingExample], given: GivenKind = "duration"
) -> tuple[np.ndarray, np.ndarray]:
    """Examples must be sorted by start_time ascending — each row's fitness-proxy
    feature is computed only from the examples preceding it in the list, so an
    unsorted input silently produces leakage-safe-looking but wrong features rather
    than raising. Returns (X, y): y is actual_distance_m when given="duration"
    (predicting distance from a given duration), or actual_duration_s when
    given="distance" (the inverse query)."""
    feature_names = FEATURE_NAMES_BY_GIVEN[given]
    rows = []
    targets = []
    for i, example in enumerate(examples):
        earlier = examples[:i]
        feature_dict = build_feature_dict(example, earlier, given=given)
        rows.append([feature_dict[name] for name in feature_names])
        targets.append(
            example.actual_distance_m if given == "duration" else example.actual_duration_s
        )
    return np.array(rows, dtype=float), np.array(targets, dtype=float)
