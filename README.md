# running-predictor

Predicts achievable running distance/duration from a workout's duration and target
heart rate, with probabilistic (quantile) output — not just a point estimate. Part of a
personal running-analytics ecosystem; see `docs/architecture.md` for how it fits with
the sibling repos (`garmin-running-data`, `weather-context`, `running-analytics`).

## Why quantiles, not a point estimate

The cost of a distance prediction being wrong is asymmetric: better to have a route or
time budget that's slightly too generous than to run out of distance/time mid-workout.
Every prediction returns a full quantile distribution plus a `conservative_estimate` —
deliberately a **high** quantile (default p90), the number to plan around so the actual
outcome is unlikely to exceed it. See `docs/modeling.md` for the full reasoning.

## Usage

```python
from running_predictor.predict import predict_distance, predict_duration

result = predict_distance(duration_minutes=45, target_hr=150)
print(result.point_estimate, result.conservative_estimate, result.quantiles)

result = predict_duration(distance_m=8000, target_hr=150)
```

Or via the CLI:

```
rp build-examples          # joins garmin-running-data + weather-context into a local cache
rp train                   # fits baseline + step-up models for both directions
rp evaluate-models         # expanding-window leave-one-out validation
rp predict --duration-minutes 45 --target-hr 150
rp predict --distance-km 8 --target-hr 150
```

## Setup

```
uv sync
cp .env.example .env   # fill in DATA_DIR and, if non-default, GARMIN_DATA_DIR/WEATHER_DATA_DIR
uv run pytest
```

Depends on `garmin-running-data` and `weather-context` as local path dependencies —
both must be checked out as sibling directories under `code/side-projects/`.

## What this is (and isn't) scoped to do

Prediction and (eventually) simulation only — no route generation, no gamification.
See `docs/roadmap.md` for the full long-term vision, tiered NOW/NEXT/LATER/EXPERIMENTAL,
and `docs/architecture.md` for why this is a separate repo from `running-analytics`.

## Known limitations (MVP)

- Real prescribed-workout data (from `garmin-running-data`'s Phase 1 ingestion) is
  currently sparse — most training examples fall back to the `actual_proxy` fidelity
  (using a completed run's actual duration/HR as a stand-in for what was targeted).
  This improves automatically as prescribed-workout ingestion accumulates history.
- No stored "home location" anywhere in the ecosystem yet, so `predict_distance`/
  `predict_duration` don't auto-fetch a forecast — pass a `weather_context.
  WeatherObservation` explicitly if you want weather factored in.
- Small dataset (real activity history currently in the hundreds, prescribed-workout
  matches far fewer) — evaluation results should be read as "does the pipeline work,"
  not as statistically validated model quality. See `docs/modeling.md`.
