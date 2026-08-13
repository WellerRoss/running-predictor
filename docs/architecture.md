# Architecture

## Why this is its own repo

The original ecosystem architecture plan (in the personal running-ecosystem project's
plan doc) slated "workout-distance prediction" as a feature of `running-analytics`. This
repo diverges from that on purpose: the full vision here (probabilistic prediction,
eventually a mechanistic simulation engine, race simulation, run/walk strategy
optimization, a generalized what-if engine) is much bigger in scope and has a much
faster iteration cadence than `running-analytics`' current job (derived metrics + a
daily report). Bundling them would make `running-analytics` a kitchen sink over time.
Confirmed with the user directly before starting.

## Data flow

```
garmin-running-data                    weather-context
  Activity, ActivitySample                historical(lat, lon, timestamp)
  PrescribedWorkout (Phase 1 addition)         |
       |                                       |
       +---------------------+   +-------------+
                             \   /
                     running_predictor.data.pipeline
                     (TrainingExample: joins activity + prescribed
                      workout + weather, tags fidelity)
                                  |
                     running_predictor.data.features
                     (leakage-safe feature vectors)
                                  |
                     running_predictor.models
                     (PredictionModel Protocol: baseline, quantile regression)
                                  |
                     running_predictor.predict
                     (predict_distance / predict_duration, quantile output)
                                  |
                    [future: running-route-planner consumes
                     DistancePrediction/DurationPrediction as an input]
```

`running-analytics` is a **parallel sibling**, not a dependency — this repo does not
import it. If a future feature set wants `cardiac_drift`/`run_walk_intervals` from
`running_analytics.metrics`, that's an explicit decision to add the path dependency,
not assumed.

## Repo boundary going forward

- **This repo (`running-predictor`)**: prediction and (eventually) simulation only. No
  route generation, no map data, no gamification logic — those are explicitly out of
  scope here (see roadmap.md's EXPERIMENTAL tier).
- **`running-route-planner`** (future, per the original ecosystem plan's Phase 4): will
  consume this repo's `DistancePrediction`/`DurationPrediction` as an input to route
  sizing. Nothing in this repo should preclude that — the prediction interface's
  quantile output and `conservative_estimate` (a *high* quantile — see modeling.md) are
  designed with that consumer in mind.
- **`garmin-running-data`**: owns all Garmin ingestion, including the prescribed-workout
  ingestion added as this project's Phase 1 (`PrescribedWorkout`, `WorkoutStep`,
  `garmin_running_data.joined.activities_with_prescribed_workouts`). This repo never
  talks to the Garmin API directly — "don't duplicate ingestion" is a hard rule in this
  ecosystem.

## Config collision (worth remembering)

`garmin-running-data` and `weather-context` each have their own `Settings` keyed on a
bare `DATA_DIR` env var, resolved relative to the process's cwd. Calling their
`get_settings()` directly from this repo's process (different cwd) would silently
resolve both to *this* repo's `DATA_DIR` instead of theirs — not an error, just wrong
data (this actually happened during development: `rp build-examples` silently built 0
examples against an empty directory). Fixed by giving this repo explicit
`garmin_data_dir`/`weather_data_dir` settings (see `config.py`) and passing them through
explicitly (`weather_context.historical(..., settings=...)`) rather than relying on
cross-repo env-var auto-discovery.
