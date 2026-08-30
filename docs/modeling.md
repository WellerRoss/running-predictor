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
