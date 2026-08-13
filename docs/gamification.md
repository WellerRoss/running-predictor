# Gamification — hooks only, not implemented

Not built in this repo. This is where a future gamification layer (feeding the broader
Infinite-Worlds-style interactive story/game the user is working toward across the
ecosystem) would attach, and the design principle it must follow to avoid a real
failure mode: rewarding unnecessary training volume.

## Attachment points this repo provides

- `predict_distance`/`predict_duration`'s output (`DistancePrediction`/
  `DurationPrediction`), specifically the prescribed workout's duration/distance vs.
  what quantile the actual outcome fell into — a natural "did you execute the
  prescription well" signal.
- The NEXT-tier post-run feedback log (roadmap.md) — predicted vs. actual distance/
  duration/HR, once it exists, is the richer version of the same signal.
- `TrainingExample.fidelity` — whether a given completed run was matched to a real
  prescribed workout at all is itself informative (e.g. "did you follow your plan today"
  is a different, and arguably more interesting, signal than raw mileage).

## The one rule that matters here

**Do not incentivize unnecessary training volume.** Reward *executing the intended
workout*, not simply doing more. If a workout (from this repo's prediction, from
`garmin-running-data`'s ingested Garmin Coach plan, or from a manually authored
structured workout) prescribed 45 minutes, running 70 minutes should not automatically
earn substantially more reward than successfully completing the intended 45 minutes.
This is stated as a hard principle in the original brainstorm, not a suggestion — a
reward system that gets this wrong actively works against the user's actual training
goals and, worse, their health (overtraining, injury risk).

Ideas worth experimenting with once this is actually built (none implemented, all
preserved from the original brainstorm):
- Cap rewards at the prescribed workout duration/distance.
- Diminishing/log-scale reward curves rather than linear-with-volume.
- Incorporate workout execution/accuracy (how close to the prescription, not just "did a
  run happen") and acute/chronic workload ratios so the system can distinguish
  productive consistency from unsustainable spikes.
- Reward adherence to the training prescription and consistency/completion over raw
  volume.
- Reward exploration (see route_optimization.md's novelty/Shroud-of-War ideas) without
  encouraging unsafe extra mileage to chase it.

Potential reward types (concept only): story progression, LLM-generation budget,
image-generation budget, exploration XP, map discovery, neighborhood completion,
achievements, route streaks, "rediscovery" rewards.

## Explicitly out of scope right now

Any actual XP ledger, achievement system, or story-engine integration — those belong to
`life-gamification-engine` and `infinite-adventure` per the original ecosystem
architecture plan, not this repo. This doc exists so the reward-design principle above
survives until that work starts, not to scope that work itself.
