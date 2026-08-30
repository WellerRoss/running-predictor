# Modeling

## Model interface

`models/protocol.py`'s `PredictionModel` is deliberately array-in/array-out
(`fit(X, y)`, `predict_quantiles(X, quantiles) -> ndarray`), not aware of
`TrainingExample` or any domain type. `data/features.py` owns the translation from
domain data to plain feature vectors. This means a future mechanistic simulator, wrapped
to emit quantiles from whatever internal state it likes, can conform to the same
Protocol without the rest of the system (validation, the prediction interface) needing
to change — see roadmap.md's LATER tier.

## Baseline: `LinearResidualQuantileModel`

OLS point prediction (`numpy.linalg.lstsq`) + empirical residual quantiles: fit the mean
model, compute residuals on the training set, and for a given quantile level add that
residual's empirical quantile to the point prediction.

This is the standard small-n-appropriate approach — a direct pinball-loss quantile fit
is unstable at the dataset sizes this project expects (dozens to low hundreds of rows
even after a full historical backfill; see "Small-n validation" below).

**Documented simplification**: this assumes homoscedastic residuals — that the spread
of the residual distribution doesn't depend on the predicted value. In reality, longer
runs probably have more absolute-distance variance than shorter ones. Not addressed in
the baseline; the step-up model below is the first attempt at fixing it. Empirical
quantiles of a fixed sample are monotonic in q by mathematical construction (sorted-
order interpolation), so this model's output never needs the crossing correction below.

## Step-up: `QuantileRegressionModel`

A separate linear quantile regression per requested level, via `statsmodels.QuantReg`
(chosen over hand-rolling a pinball-loss optimizer — boring and well-tested, worth the
one extra dependency). Lets predicted spread vary with the features (e.g. wider bands on
hot days), which the baseline's fixed-shape residual shift can't do.

Gradient-boosted quantile trees (LightGBM/XGBoost) are explicitly **not** MVP — they
need more data than this project currently has to be trustworthy. Revisit once the
dataset reaches the low thousands of rows (see roadmap.md NEXT tier).

## Quantile crossing

Fitting each quantile level independently has no built-in guarantee against crossing
(e.g. a predicted p75 below the predicted p50 for the same input) — this is a known,
common failure mode at small n, not a rare edge case, so it's handled in code rather
than only checked for in tests.

`models/monotonic.py`'s `enforce_monotonic_quantiles` sorts a row of quantile
predictions into non-decreasing order to match the sorted quantile levels — the standard
"quantile rearrangement" fix (Chernozhukov, Fernández-Val & Galichon, 2010): sorting is
itself a valid estimator of the true quantile function, not a cosmetic patch. Applied at
the single choke point in `predict.py`'s `_predict()` helper, not duplicated per-model,
so no new prediction entry point can forget it. `evaluation/validation.py` additionally
logs the *raw* (pre-correction) crossing rate as a diagnostic — a high rate is a signal
the step-up model is unstable at the current n, worth watching as more data accumulates.

## Quantile levels and the conservative-estimate direction

Default grid: `[0.1, 0.25, 0.5, 0.75, 0.9]` — a defensible five-point spread; the 0.1/0.9
tails are less noisy to estimate at this data scale than 0.05/0.95 would be.

**`conservative_estimate` pulls a HIGH quantile (0.9), not a low one — this was
corrected during design review and is worth getting right.** The asymmetric-loss framing
this whole project is built around: coming home with prescribed workout time still
remaining (a route sized too short, or a time budget too tight) is worse than finishing
early with time to spare. So the "safe" number to plan around is one the actual value is
*unlikely to exceed* — a high quantile — not the median, and not a low quantile either
(a low quantile would systematically undershoot, which is the exact failure mode this is
meant to avoid). This applies symmetrically to both prediction directions:
`DistancePrediction.conservative_estimate` (size a route at least this long) and
`DurationPrediction.conservative_estimate` (budget at least this much time).

## HR feature construct-validity fix

`target_hr_mid` is populated **only** from a real prescribed target
(`prescribed_target_hr_low`/`high`, source = a matched `PrescribedWorkout`) — never
backfilled from `actual_avg_hr` on `actual_proxy`-fidelity rows. `actual_avg_hr` is
realized post-run information, mechanically entangled with the distance actually covered
under a fixed duration (a runner's achieved HR and achieved distance are two views of
the same effort, not an independent input → output pair). Using it as a stand-in target
would make those training rows artificially easy in a way that doesn't generalize: a
real prediction query only ever supplies an *intended* target HR, never a realized one.
Missing `target_hr_mid` is handled via the standard mean-imputation + boolean-indicator
pattern (`target_hr_known`), not silently substituted with a non-comparable quantity.
Duration is treated differently (prescribed if available, else actual) — actual elapsed
duration is a much closer analog to intended duration than achieved HR is to intended
HR, since runs are usually deliberately time-boxed and execution tracks the intention
closely. This asymmetry is intentional, not an oversight.

## Recent-fitness-proxy simplification

The MVP feature set includes a leakage-safe trailing ~28-day fitness signal
(`recent_fitness_proxy`, computed only from strictly-earlier examples — see
`test_recent_fitness_proxy_excludes_future_examples_even_if_passed` for the guard test).
It's implemented as trailing **average pace** (m/s), not the literal "pace-at-a-given-HR"
from the original brainstorm — a true HR-conditioned pace curve needs per-sample HR/pace
curve fitting per activity, real complexity not justified for a first version. Revisit
if validation residuals show a fitness-trend pattern this simpler proxy misses (NEXT
tier in roadmap.md).

## Small-n validation

`evaluation/validation.py` uses expanding-window leave-one-out, time-sorted (train on
everything strictly before the test point, never after — see
`test_expanding_window_splits_never_leak_future_into_train`). At `n < 100` (this
project's expected range for a while), `EvaluationResult.small_n_caveat` is set and the
CLI prints an explicit warning: these numbers indicate whether the pipeline runs
end-to-end and whether calibration is roughly sane, not that the model is statistically
validated. Don't over-read a specific pinball-loss number at this n.

## Evaluation results log

(Update this section each time `rp evaluate-models` is run against real data, so trends
over time — as more real activities and prescribed-workout matches accumulate — are
visible without re-deriving them.)

- **2026-08-13**: first real run after the historical backfill (658 activities, 612
  running, 2022-01-10 to 2026-08-13) and prescribed-workout ingestion (7 coach-adaptive
  workouts synced, 1 matched to a completed activity so far — matches are inherently
  sparse until ingestion has been running for a while, see
  `garmin-running-data/docs/adaptive_plan_probe_findings.md`). 610 training examples
  built (609 `actual_proxy`, 1 `prescribed`).

  **Important caveat on reading these numbers**: with only 1/610 examples at
  `prescribed` fidelity, this evaluation is almost entirely testing "predict actual
  distance from actual duration + weather + fitness trend" (the `actual_proxy` path),
  not genuine prescribed-target-based prediction — `target_hr_mid`/`target_hr_known`
  are unknown-imputed for essentially the whole dataset. That's a materially easier,
  more mechanical task (actual duration and actual distance are close to linearly
  related for a given runner) than what this repo is ultimately for. Re-evaluate once
  prescribed-fidelity examples make up a meaningful share of the dataset — that
  requires `grd sync-workouts` to have been running on a recurring schedule for a
  while, since the coach-adaptive source can't be backfilled (see
  `garmin-running-data/docs/adaptive_plan_probe_findings.md`).

  Expanding-window LOO results (`min_train_size=5`, `n=610`, well above the small-n
  threshold so no plumbing-only caveat applies — though the fidelity caveat above still
  does):

  | direction | model | crossing rate | q0.1 (loss / cov) | q0.25 | q0.5 | q0.75 | q0.9 |
  |---|---|---|---|---|---|---|---|
  | duration→distance | baseline | 0.00% | 187.1 / 12.6% | 247.1 / 21.5% | 258.3 / 43.0% | 196.1 / 69.6% | 111.2 / 89.1% |
  | duration→distance | quantile_regression | 21.16% | 168.5 / 21.8% | 268.3 / 39.0% | 301.7 / 61.7% | 220.5 / 81.0% | 118.9 / 91.4% |
  | distance→duration | baseline | 0.00% | 42.7 / 11.4% | 77.6 / 32.2% | 104.9 / 56.9% | 102.8 / 78.5% | 80.3 / 86.6% |
  | distance→duration | quantile_regression | 11.24% | 44.3 / 6.8% | 85.2 / 15.0% | 122.1 / 33.1% | 114.6 / 57.9% | 78.0 / 80.5% |

  (loss units: meters for duration→distance, seconds for distance→duration; coverage =
  fraction of held-out points where actual ≤ predicted quantile, nominal target equals
  the quantile level, e.g. q0.5 should cover ~50%.)

  Observations: the baseline's coverage tracks nominal levels reasonably well at the
  tails (q0.1, q0.9) but is off in the middle (q0.5 covering 43-57% instead of 50% is
  within plausible noise at this n, not alarming). The step-up quantile-regression
  model shows a non-trivial raw crossing rate (11-21% of test points before correction)
  — expected per docs/modeling.md's crossing-correction section, but worth watching:
  if this rate stays high as more data accumulates, it's a sign the per-quantile fits
  are unstable and the baseline may be the more trustworthy model in practice despite
  being the simpler one. `statsmodels.QuantReg` also hit its iteration limit on nearly
  every fit at this n (`IterationLimitWarning`) — another small-data symptom, not
  necessarily wrong, but a reason not to over-trust the step-up model's numbers yet.

- **2026-08-30**: re-evaluated per the caveat above, now that `grd sync-activity-details
  --all` (run in `garmin-running-data`) has backfilled real prescribed-workout matches
  retroactively — 313/462 `prescribed_workouts` rows now have a matched
  `source_activity_id`, up from 1 on 2026-08-13. `rp build-examples --refresh` produced
  **621 examples, 298 prescribed / 323 actual_proxy (48% prescribed)**, a fundamentally
  different mix from the near-0% prescribed dataset the last evaluation actually tested.

  Expanding-window LOO results (`min_train_size=5`, `n=621`):

  | direction | model | crossing rate | q0.1 (loss / cov) | q0.25 | q0.5 | q0.75 | q0.9 |
  |---|---|---|---|---|---|---|---|
  | duration→distance | baseline | 0.00% | 223.6 / 13.5% | 308.6 / 22.4% | 337.6 / 38.0% | 264.9 / 66.6% | 166.5 / 87.5% |
  | duration→distance | quantile_regression | 18.34% | 198.9 / 18.0% | 318.4 / 34.9% | 369.4 / 53.7% | 298.6 / 74.7% | 185.2 / 88.2% |
  | distance→duration | baseline | 0.00% | 43.0 / 11.2% | 77.4 / 31.5% | 105.6 / 56.8% | 103.2 / 77.6% | 80.2 / 86.2% |
  | distance→duration | quantile_regression | 14.29% | 42.7 / 9.4% | 84.3 / 17.9% | 119.2 / 37.2% | 110.9 / 61.9% | 73.2 / 81.0% |

  **Key finding — the two directions diverged once real prescribed data dominated**:
  duration→distance (the direction `rrp generate --duration-minutes` actually calls)
  got measurably *worse* across nearly every quantile versus the 2026-08-13 numbers
  (e.g. baseline q0.5 loss 337.6 vs 258.3, q0.25 loss 308.6 vs 247.1) — exactly the
  outcome the earlier caveat predicted: predicting distance from a *prescribed*
  duration+target-HR is a genuinely harder task than the near-tautological "predict
  actual distance from actual duration" the earlier eval was mostly testing. This is
  the model getting evaluated honestly for the first time on its real intended job, not
  a code regression. distance→duration, by contrast, barely moved (e.g. baseline q0.5
  loss 105.6 vs 104.9) — that direction's accuracy doesn't seem to depend much on the
  fidelity mix, plausibly because pace-given-a-known-distance is a more stable
  relationship than pace-given-a-prescribed-duration+HR-target regardless of whether
  the duration was actual or prescribed.

  The step-up model's raw crossing rate is still meaningfully high (14–18%, plus
  persistent `IterationLimitWarning`/`ConvergenceWarning` from `statsmodels.QuantReg`)
  even at n=621 — the small-data instability flagged on 2026-08-13 hasn't resolved with
  more data alone. Worth investigating directly (better solver settings, fewer
  quantile-varying features, or accepting the baseline as more trustworthy for
  duration→distance specifically) rather than assuming further data accumulation alone
  fixes it.

- **2026-08-30, later the same day — added `elevation_gain_m`**: real
  point-by-point data (per-sample `elevation_m`, already loaded per activity via
  `pipeline.py`'s `_load_samples` but previously discarded right after finding a
  GPS fix) turned into a real feature: total positive elevation change across the
  activity. 100% real coverage across all 621 examples in this dataset (mean
  121m, up to 1650m — real, informative variance, not degenerate). Missing (not
  0.0) is used for any activity without real elevation readings (e.g. a
  treadmill run), the same `*_known`-indicator pattern every other feature here
  already uses — confirmed as a real, non-hypothetical case earlier via a
  live sample-coverage check (~1 in 8 sampled activities had zero elevation
  data).

  **Result — roughly neutral to slightly worse, not a clear win**, evaluated
  against the identical 2026-08-30 (morning) baseline above (same `n=621`,
  same expanding-window LOO, only the feature set changed):

  | direction | model | crossing rate | q0.1 (loss / cov) | q0.25 | q0.5 | q0.75 | q0.9 |
  |---|---|---|---|---|---|---|---|
  | duration→distance | baseline | 0.00% | 234.7 / 14.1% | 316.4 / 24.7% | 344.6 / 39.9% | 269.0 / 66.4% | 169.5 / 88.5% |
  | duration→distance | quantile_regression | 20.94% | 205.8 / 19.6% | 319.5 / 36.2% | 369.5 / 54.1% | 296.8 / 73.9% | 185.8 / 86.7% |
  | distance→duration | baseline | 0.00% | 45.0 / 9.3% | 76.4 / 27.4% | 104.1 / 49.8% | 103.1 / 72.9% | 82.6 / 86.0% |
  | distance→duration | quantile_regression | 19.81% | 42.5 / 10.4% | 84.4 / 18.2% | 119.3 / 37.3% | 112.1 / 58.6% | 76.1 / 77.0% |

  Every baseline loss got slightly *worse* (e.g. duration→distance q0.5: 344.6
  vs 337.6). More notably, the step-up model's raw crossing rate got worse in
  **both** directions (duration→distance 20.94% vs 18.34%; distance→duration
  19.81% vs 14.29%) — adding a feature that doesn't carry much independent
  signal at this `n` can destabilize an already-unstable per-quantile fit
  rather than help it, consistent with the small-n instability already flagged
  on 2026-08-13.

  **Likely cause, worth trying before writing elevation off**: `elevation_gain_m`
  is used here as a raw *total* (meters), which is naturally correlated with
  `duration_s`/`distance_m` themselves — a longer run accumulates more absolute
  climb on the same terrain almost by construction, so the model may be getting
  a noisy, partially-redundant copy of a feature it already has, not new
  independent information. A **grade-normalized version**
  (`elevation_gain_m / actual_distance_m`, average grade rather than total
  climb) would separate "this route is hilly" from "this run was long," and is
  the natural next thing to try before concluding elevation genuinely doesn't
  help — not built yet, a real follow-up.

  Real gap this doesn't close (documented, not fixed): `predict.py`'s
  single-query `_feature_vector()` has no route/course info for a not-yet-run
  workout, so `elevation_gain_m`/`elevation_gain_known` are always left
  "unknown" (0.0/0.0) at actual prediction time, identical to how
  `recent_fitness_proxy` is already handled there. Unlike the fitness proxy,
  there's a plausible concrete path to closing this specific gap:
  `running-route-planner`'s own street graph already carries real edge
  lengths, and a candidate route's elevation profile could in principle be
  derived from it (or a DEM lookup) before the run happens — not built, real
  future integration work across the two repos, not a same-repo fix.

## Further feature-engineering / methodology ideas (brainstormed, not yet built)

Prompted by the 2026-08-30 finding that `duration→distance` genuinely struggles
once evaluated honestly on real prescribed-target data — real point-by-point
per-sample data (`ActivitySample`: `hr`, `pace_s_per_km`, `cadence`, `power_w`,
`elevation_m`, `distance_accum_m`, all keyed by `timestamp`) is available for
every activity via `garmin_running_data.storage.Storage.read_samples`, and only
`elevation_m` (above) is used for anything today.

**Important framing point, worth being explicit about**: a literal
sequence-to-sequence time-series *forecasting* model (predict the rest of a run
from its own first K minutes) doesn't fit this repo's actual prediction task —
`predict_distance`/`predict_duration` are queried *before* a workout starts,
with no partial in-run trace to condition on. Any real "time series" framing
here has to operate on the sequence of **past runs** (cross-activity, ordered by
calendar date) or extract **per-activity summary statistics** from each run's own
point-by-point trace to use as ordinary cross-sectional features — not condition
a forecast on an in-progress run that, by construction, hasn't happened yet at
query time.

- **HR-pace efficiency curve per activity** (the closest real approximation to
  the original brainstorm's "pace-at-a-given-HR" idea that `recent_fitness_proxy`'s
  own docstring explicitly deferred as too complex for the MVP): fit a simple
  per-activity regression of `pace_s_per_km` against `hr` across that run's own
  samples (excluding an initial warm-up window, where HR genuinely lags pace) —
  the fitted slope/intercept is a real, per-run fitness signal richer than the
  current `recent_fitness_proxy`'s flat trailing-average pace, since it separates
  "ran fast" from "ran fast at a low HR" (the latter being the real fitness
  signal, the former conflating fitness with just how hard that particular day's
  effort happened to be). Aggregate across the trailing window the same way
  `recent_fitness_proxy` already does (mean of the per-activity slopes), so this
  is additive to the existing feature, not a replacement, until it's shown to be
  better.
- **Reframe `recent_fitness_proxy` as a real state-space/EWMA estimate** instead
  of a fixed 28-day trailing window average — the actually-defensible "time
  series" angle for this repo's real prediction task (operating on the
  cross-activity calendar sequence, not within one run). An exponentially-
  weighted moving average (or a simple Kalman filter with a fitness "state" that
  updates after each run) would weight recent form more smoothly than a hard
  28-day cutoff, and naturally handles the sparse/irregular spacing between real
  runs better than a fixed window does. Directly actionable, moderate effort —
  worth prioritizing over the harder per-sample ideas below if the elevation
  feature's evaluation shows real gains and more of the same general idea (richer
  fitness signal) seems worth pursuing.
- **Cardiac drift / within-run HR decay rate**: the rate at which HR rises over
  a run at roughly constant pace (or conversely, pace decays at constant HR) is
  a real, individually-variable fatigue-resistance signal — a runner whose HR
  drifts less over a long run at a given effort likely sustains a prescribed
  long-duration target better than one whose HR drifts a lot. Needs real care:
  separating genuine drift from pace changes the runner chose on purpose (a
  planned negative split, a hill) rather than fatigue — not a trivial slope fit,
  worth scoping properly before building, not a quick win like elevation was.
- **Pacing-strategy feature (negative/positive split ratio)**: second-half pace
  vs. first-half pace, aggregated over the trailing window — a per-runner
  behavioral signal (does this runner typically go out too fast and fade, or
  hold back and finish strong) that could improve predictions for
  longer-than-typical prescribed durations specifically, where pacing strategy
  matters most.
- **Weather × elevation interaction**: heat and hills probably compound (harder
  to sustain effort on a hot, hilly route than either factor alone would
  suggest) — a real interaction term worth trying once elevation's own
  standalone contribution is understood from the evaluation above, not before
  (adding an interaction term before knowing the main effect works is premature).
- **Close the `predict.py` single-query gap** for both `recent_fitness_proxy`
  and `elevation_gain_m`: let `predict_distance`/`predict_duration` optionally
  accept a precomputed value for either (the caller — e.g. a future
  `running-route-planner` integration that already has a candidate route's
  real elevation profile, or a cron job that keeps a runner's current fitness
  estimate up to date) instead of always treating them as unknown at query
  time. Real, valuable, and unlike the ideas above doesn't require new feature
  engineering — just wiring an existing computed value through an interface
  that currently has nowhere to put it.
