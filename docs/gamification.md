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

## Training-load as a state signal, not a penalty (refined 2026-08-30)

Acute/chronic workload (or a similar training-load concept) is still worth using, but
the framing matters: prefer **"athlete/character state reflects current
fatigue/recovery status"** over **"you trained too much, so points are taken away."**
A harsh penalty system fights the user; a state signal informs them. Concretely:
- A healthy load state gives normal/full reward opportunity.
- Excessive load caps additional upside rather than actively subtracting from it.
- Recovery/rest actions become *more* valuable when the state signal reads fatigued —
  the system nudges toward recovery by making rest rewarding, not by punishing
  exertion after the fact.
- Any character/world flavor text can reflect fatigue/recovery state directly (a
  visibly tired character, a "resting" world-state) rather than a bare number.
- Treat load as one imperfect signal among several, not a single ratio the user could
  learn to game — don't build a system whose only feedback loop is "keep this one
  number in a green zone."

## Make rest feel productive, not empty

A rest day should not read as "nothing happened." Once there's an actual game/story
layer, rest-day mechanics (crafting, research, base-building, character recovery, gear
repair, story progression that needs no additional physical load) keep the system
aligned with durable training instead of creating pressure to exercise every single
day to "make progress." This is a direct extension of the no-penalty framing above —
if rest is the only state where nothing rewarding happens, the incentive gradient
still points toward overtraining regardless of how gently the load system is worded.

## Hidden discoveries and achievements, not a checklist

Two related ideas, both about *how* things get revealed rather than *what* gets
tracked:
- **Surprise discoveries**: the system can place hidden items/discoveries in the
  world without telling the user beforehand — not where, not what, not whether a
  given run will unlock anything. Reveal only after a run syncs ("You discovered
  ___ while running through this area"). Plausible triggers: traversing a specific
  segment, entering a region (see route_optimization.md item 2b), clearing a
  previously-fogged cell, completing some hidden geographic pattern.
- **Hidden achievements**: discovered after the fact rather than explicitly assigned
  as quests — a perfect loop with no retracing, visiting every region in an area,
  crossing every bridge in a region, fully exploring a neighborhood, rediscovering
  an area neglected for a year.

The design goal for both is the same: preserve a sense of exploration. The moment
every one of these becomes a visible checklist item, it stops being a discovery and
starts being a chore — which is exactly the volume-gamification failure mode this
doc's core rule already warns against, just applied to *engagement* instead of
*mileage*.

## Event-driven architecture (future direction, not built)

A useful long-term pattern, once there's enough here to warrant it: core running
systems (this repo, `running-route-planner`, `garmin-running-data`) emit events —
`RunCompleted`, `SegmentVisited`, `RegionEntered`, `CellDiscovered`,
`CellRediscovered`, `WorkoutCompletedAsPrescribed`, `NewPersonalRouteFound`,
`ItemDiscovered`, `RecoveryDayCompleted` — and downstream systems (achievements,
loot/discoveries, story progression, exploration state, analytics, notifications)
listen independently. The point is keeping gamification decoupled from route
generation and workout prediction, not any particular message-bus technology.
**Do not build a full event bus now** — this is preserved as the architectural
shape to grow into once there's a second real consumer of these events, not a
thing to scaffold speculatively.

## Memory as the shared primitive

The most important architectural idea from the 2026-08-30 brainstorm to preserve:
instead of every subsystem independently storing its own simple binary
`visited=true`, model a shared **place-memory** object per segment/cell/region —
first visited, last visited, visit count, familiarity strength, recency, confidence,
historical usage density, and any discoveries associated with it. Multiple systems
then *derive* behavior from that one shared memory rather than maintaining their own
disconnected notion of visited/unvisited:

- fog/shroud state (route_optimization.md item 7) — if memory of a place fades, fog
  gradually returns.
- novelty scoring and rediscovery detection.
- route preference (familiar vs. exploratory run-intent).
- exploration rewards and hidden-item eligibility.
- suggestions to revisit neglected areas ("you haven't explored this region in eight
  months") without an explicit quest system driving it.
- a shift in reward emphasis as familiarity grows — highly familiar places might
  shift reward from discovery-flavored toward mastery/efficiency-flavored, using the
  same underlying memory value.

The experiential goal this serves: the world should gradually feel like it remembers
the user specifically — where they run often, where they used to run but have
neglected, which regions feel familiar vs. still mysterious, what they discovered
where, which route choices they tend to make. That personal, persistent quality is
the point; the shared-primitive architecture is what makes it achievable without
every feature reinventing its own version of "has this place been seen before."

## Design for eventual multi-user viability, without building for it now

This is being built for one user today, and that should keep driving what actually
gets built. But foundational choices (state models, reward normalization, load
concepts) should avoid baking in assumptions that make the system fundamentally
dependent on one person's absolute mileage, fitness level, geographic area, or
training volume — not because multi-user support is planned, but because avoiding
those assumptions costs little now and forecloses nothing later. Concretely, prefer
normalized/personalized framings over absolute ones: adherence to prescribed effort
(not raw distance), consistency relative to *personal* history (not a fixed
threshold), exploration relative to *one's own* map (not a global leaderboard),
training load appropriate to *individual* baseline (not a universal volume target).
This is the same principle the load-as-state section above already needs regardless
of multi-user questions — it just also happens to keep that door open.

## Explicitly out of scope right now

Any actual XP ledger, achievement system, or story-engine integration — those belong to
`life-gamification-engine` and `infinite-adventure` per the original ecosystem
architecture plan, not this repo. This doc exists so the reward-design principle above
survives until that work starts, not to scope that work itself.
