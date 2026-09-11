# Roadmap

This captures the full long-term vision from the original brainstorm (a ChatGPT-assisted
prompt the user wrote, pasted in full when starting this repo), tiered so the MVP stays
small without losing any of the ideas. If you're picking this project back up after a
long gap, read this whole file before writing code — it's the source of truth for "what
was the plan" independent of how much got built.

Original framing, worth keeping verbatim: the system should eventually behave less like
a conventional running calculator and more like **a personal running laboratory for
what-if questions**. And the standing architectural principle across every tier below:
*optimize the MVP for usefulness, testability, extensibility, and low complexity — not
theoretical completeness.* For each major idea, the question to keep asking is "what is
the simplest implementation that captures most of the value" (tree canopy before LiDAR
shadow simulation; quantile regression before a full physiological Monte Carlo simulator;
simple novelty decay before learned route preferences; periodic retraining before true
online learning).

---

## NOW (built this session)

- Duration → distance quantile prediction (`predict_distance`), and its inverse,
  distance → duration (`predict_duration`), sharing one feature/model architecture.
- Two models behind a common `PredictionModel` Protocol: a linear + empirical-residual-
  quantile baseline, and a linear quantile-regression step-up model (`statsmodels`),
  swappable without touching calling code.
- Quantile crossing correction (`enforce_monotonic_quantiles`) applied uniformly at the
  one choke point both prediction directions flow through.
- Asymmetric-loss-aware `conservative_estimate` (a *high* quantile, not the median) on
  both prediction types — see modeling.md for the exact rationale.
- Real prescribed-workout ingestion in `garmin-running-data` (two sources: user-authored
  library workouts with real structured HR/pace-zone targets, and Garmin Coach adaptive-
  plan tasks with a free-text-parsed target), matched to completed activities by
  same-day proximity.
- A small, explicitly-scoped MVP feature set (duration/distance, target HR with a
  leakage-safe missing-value pattern, temp/heat-index, interval-workout flag, a trailing-
  fitness proxy) — deliberately not the full feature list further down this doc.
- Expanding-window leave-one-out validation with an explicit small-n caveat, since real
  data here is expected to stay in the dozens-to-low-hundreds range for a while even
  after a full historical backfill.

## NEXT (near-term, natural extensions of what exists)

- **Distance-prediction v1 from the original ecosystem plan's Phase 3** — this repo
  effectively absorbs and supersedes that scoped item; no separate implementation
  needed, just noting the lineage.
- Richer feature set once residuals show a concrete need: elevation gain/loss, cadence,
  wind speed, precipitation, humidity, cardiac drift and run/walk interval breakdown
  (reusable from `running_analytics.metrics` if this repo ever adds that path
  dependency — deliberately not added yet, see architecture.md), segment/route/terrain
  features.
- Gradient-boosted quantile trees (LightGBM/XGBoost) once the dataset reaches the low
  thousands of rows — explicitly not MVP-appropriate at current data volumes.
- A genuine "pace-at-a-given-HR" fitness feature (fitting a per-activity HR/pace curve
  from `ActivitySample` data) to replace the current simplification (trailing average
  pace, not HR-conditioned) — see modeling.md's documented simplification.
- Post-run feedback/calibration loop: log predicted vs. actual after every run
  (predicted distance, actual distance, prediction interval, actual duration, predicted
  vs. actual HR, cardiac drift, run/walk transitions, weather forecast vs. observed,
  route predicted vs. taken if/when route generation exists). Evaluate: prediction
  error, calibration (were the quantile intervals actually well-calibrated?), systematic
  bias by heat, humidity, workout type, duration, HR target, terrain, recent workload.
  Periodic retraining is fine; avoid fragile true online learning unless justified.
- A stored "home location" concept somewhere in the ecosystem, so `predict_distance`/
  `predict_duration` can auto-fetch a forecast instead of requiring the caller to pass a
  `WeatherObservation` explicitly (see predict.py's current limitation).

## LATER (bigger, still realistic — the meat of the original vision)

### Generalized "what-if" engine

Long term, don't hard-code inputs/outputs around only duration → distance. Support
specifying:
- **Known/fixed variables**: route, distance, duration, HR target, workout type,
  weather, terrain, desired finish time.
- **Flexible/decision variables**: pace, where/how long to walk, route choice, effort
  allocation.
- **Objectives**: maximize probability of completing the prescribed duration, minimize
  expected finish time, minimize physiological cost, minimize late-run fatigue, maximize
  novelty, maximize shade, minimize crossings, maximize uninterrupted running, maximize
  training quality.

This state/decision/constraint/objective separation should shape the architecture even
before it's fully implemented — the current `PredictionModel` Protocol's array-in/array-
out design and `predict_distance`/`predict_duration`'s symmetric structure are early
steps toward this, not the finished thing.

**First concrete instance, flagged 2026-09-11 (not scoped or built)**: a genuine third
direction, distinct from both functions that exist today. `predict_distance`/
`predict_duration` both take `target_hr` as an optional *input* feature; the user wants
the inverse — **distance + a goal/desired duration as fixed inputs, target HR (or an
HR range/plan) as the solved-for output** — "generate an HR plan for a run based on
distance and goal time." Real user framing: this will likely grow to factor in weather
too (a hot/humid forecast should shift the recommended HR plan down for the same
distance/goal-time pair), and "might be the task that ends up being best solved by some
sort of simulation approach" rather than a third quantile-regression direction bolted
onto the current model — i.e. this may be the concrete first real client of the
Mechanistic simulation engine section directly below, not a fourth `PredictionModel`
direction. Not scoped further than this paragraph; a real design pass (single HR value
vs. a pacing plan with phases, how it composes with `conservative_estimate`'s existing
asymmetric-risk framing, whether it needs the simulation engine or a simpler first cut
suffices) is future work, done in `running-predictor` since that's where this
capability belongs (target-HR-from-distance-and-duration is a prediction/planning
question, not a routing one) even though the request itself came up while working on
`running-route-planner`.

### Mechanistic simulation engine

Eventually represent, explicitly: pace, heart-rate response, cardiac drift, run/walk
transitions, terrain, fatigue accumulation, weather effects, elevation, energy
expenditure, recovery from walking, surface differences. Architect so this can coexist
with or replace the current supervised model — the `PredictionModel` Protocol is
deliberately array-in/array-out for exactly this reason: a simulator wrapped to emit
quantiles can conform to the same interface without the rest of the system knowing the
difference.

### Segment-level race simulation

Given exact race route, elevation profile, grade, surface, forecast/weather, wind, aid
stations, expected fatigue, HR behavior, cardiac drift, run/walk strategy → simulate the
race segment by segment, producing: finish-time distribution, expected splits, HR
trajectory, pace trajectory, walk segments, fatigue trajectory, uncertainty. Eventually
for road races, marathons, ultras, potentially trail races.

### Run/walk strategy optimization

Not "prescribe where to walk" but "explore strategies": if X total minutes will be spent
walking, where should those walk segments occur? A steep uphill might be a good place to
walk because running it costs substantial energy, the pace difference between running
and fast-walking there may be small, and the preserved energy could improve later
running pace — a downstream-effect decision, not a local one, which is exactly why
simulation is the right tool here rather than a hard-coded rule ("walk hills"). Possible
optimization targets: finish time, energy expenditure, physiological stress, probability
of maintaining target HR, late-race fatigue, durability, or some combination.

## EXPERIMENTAL / PIE-IN-THE-SKY (remembered, not driving current architecture)

### Route generation (deferred to a future `running-route-planner` repo)

This repo's job is only to keep `DistancePrediction`/`DurationPrediction`'s output
interface clean enough for that future repo to consume — none of the below is
implemented here.

- **Multiple candidate routes, not one "optimal" route** — think Pareto frontier /
  diverse candidate set. Possible personas (concept only, not implemented): Conservative
  (high probability of enough distance), Balanced, Efficient (close to expected
  distance), Explorer (maximize novelty), Comfort (shade/familiar sidewalks/fewer
  crossings), Workout (optimized for a specific workout's requirements).
- **Asymmetric route-distance risk**: don't just route to the expected distance — trade
  extra distance against risk of returning home too early. Route A ~90% probability of
  still running when reaching home vs. Route B ~75% vs. Route C ~60%. Escape valves:
  optional add-on loops near home, optional cutoffs, route branches, a final
  neighborhood loop that can be added or skipped. This repo's `conservative_estimate`
  (a high quantile) is the number a route-length decision like this would key off of.
- **Workout-aware route optimization**: hard constraints vs. soft preferences vs.
  context-dependent weights, not hard-coded recipes. Recovery/easy: smooth surfaces,
  shade, low traffic, few difficult intersections. Threshold/tempo: long uninterrupted
  stretches, few stoplights, predictable surfaces. Intervals: enough uninterrupted
  distance/time to execute each rep correctly (e.g. a 6×3-minute workout shouldn't route
  through a dense intersection cluster mid-rep). Hills: intentionally seek appropriate
  grades. Fartlek: can tolerate/benefit from varied terrain.
- **Route segment feature model**: length, elevation/grade, surface, sidewalk
  presence/quality, traffic exposure, intersection complexity, road-crossing
  requirements, shade, novelty, familiarity, historical usage, direction, wind exposure,
  possibly safety features. Multiple independent scoring dimensions (novelty, comfort,
  workout suitability, shade, interruption, exploration value, confidence/data-quality)
  rather than one collapsed opaque score — the optimizer combines them per context.
- **Shade**: pragmatic progression — simple (tree-canopy coverage or another open
  spatial dataset as a proxy), better (canopy + building footprints + sun position from
  date/time/location), much later (height data/LiDAR/actual shadow casting). Don't build
  the complex version first.
- **Novelty and route-history scoring**: never-run / times-run / last-run-date /
  frequency-over-recent-windows / time-since-last-use per segment, with novelty
  decaying/recovering over time (a segment run yesterday is low-novelty; one run
  repeatedly two years ago may feel novel again). Exploration metrics: % of neighborhood
  explored ever / in the last 6 months / in the last year, never-run segments,
  rediscovered segments, neighborhood/grid completion. Don't over-engineer the exact
  formula yet — design for it.
- **"Shroud of War" exploration mode**: the routing engine may know the full route, but
  guidance intentionally hides part of it. Show how to reach an entry point, then say
  "explore for approximately X minutes / Y km, eventually reach this rendezvous point"
  without showing the intended path through the hidden region. Post-run GPS data reveals
  what was actually explored; the visualization removes the shroud from that area.
  Distinction: the routing engine knows the map: what's *revealed to the user* is a
  separate, smaller thing. Exploration states: never explored, explored historically,
  explored recently, hidden again after enough time, partial map/grid discovery. Useful
  concept: an "exploration budget" ("~1.8 miles / 20 minutes to wander before you should
  reach the rendezvous point") that preserves workout integrity while preserving
  exploration.
- **Learning route preferences from behavior**: which suggested route gets chosen, which
  get rejected, where the user deviates, which segments are repeatedly preferred/
  avoided, subjective post-run feedback if given. Doesn't need to be ML initially —
  simple preference weighting or logging is fine; preserve the concept.

### Gamification (hooks only, not implemented)

Not needed in this repo's MVP, but preserve the hook: a future gamification layer would
attach to `DistancePrediction`/`DurationPrediction` and the NEXT-tier post-run feedback
log (predicted vs. actual, execution accuracy).

Potential rewards: story progression, LLM/image-generation budget, exploration XP, map
discovery, neighborhood completion, achievements, route streaks, "rediscovery" rewards.

**Reward-design principle, worth preserving precisely**: do not incentivize unnecessary
training volume. Reward *executing the intended workout*, not simply doing more. If
Garmin (or this repo's `predict_distance`) prescribed 45 minutes, running 70 minutes
should not automatically earn substantially more reward than successfully completing the
intended 45 minutes. Ideas worth experimenting with later: cap rewards at the prescribed
workout duration, use diminishing/log-scale reward curves, incorporate workout execution/
accuracy and acute/chronic workload relationships, reward adherence to the training
prescription and consistency/completion over raw volume, reward exploration without
encouraging unsafe extra mileage.

### Confidence/uncertainty as a standing principle

Not a separate feature so much as a rule that should keep applying as the system grows:
don't hide uncertainty. Every output should carry a point estimate, an interval/
distribution, model confidence, and data-quality confidence where practical. For route
creation especially, uncertainty is something the system should *use* (to size routes,
choose personas, decide escape valves), not merely report. This repo's quantile-output
design and `fidelity_note` (surfacing whether a prediction rests on a real prescribed
target vs. an actual-effort proxy) are the first instances of this principle, not the
last.
