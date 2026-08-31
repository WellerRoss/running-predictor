# Route optimization — forward-looking design notes for `running-route-planner`

Not implemented in this repo. This is a deeper, more structured capture of the
route-generation brainstorm than roadmap.md's EXPERIMENTAL section, written so a future
`running-route-planner` repo (per the original ecosystem architecture plan's Phase 4)
doesn't have to re-derive the reasoning from scratch. Read roadmap.md's EXPERIMENTAL
tier first for the narrative version; this doc is the "if you're actually about to build
this, start here" version.

## What this repo promises that repo

- `predict_distance(duration_minutes, target_hr, workout_type, weather, ...) ->
  DistancePrediction` with a full quantile distribution, a `point_estimate`, and a
  `conservative_estimate` that is deliberately a **high** quantile (default p90) — the
  number to size a route length around so it's long enough with high probability. See
  `docs/modeling.md` for why the direction matters.
- The inverse, `predict_duration`, for "given this route's real distance, how long will
  it probably take" queries.
- `fidelity_note` on both, so a route planner can decide whether to trust a prediction
  more or less depending on whether it rests on a real prescribed workout target vs. an
  actual-effort proxy.

Nothing about route generation, map data, or segment scoring belongs in this repo — keep
that boundary. This repo's only obligation to the future route planner is keeping this
output interface clean and stable.

## Suggested phasing (not started, purely a proposal)

1. **Segment feature model**: length, elevation/grade, surface, sidewalk presence/
   quality, traffic exposure, intersection complexity, road-crossing requirements,
   shade, novelty, familiarity, historical usage, direction, wind exposure, safety.
   Multiple independent scores (novelty, comfort, workout suitability, shade,
   interruption, exploration value, confidence/data-quality) rather than one collapsed
   number — an optimizer combines them per context, not per data source.
2. **Novelty/history scoring**: per-segment never-run / times-run / last-run-date /
   recent-frequency, with decay/recovery over time (run yesterday = low novelty; run
   repeatedly two years ago may feel novel again). `garmin-running-data`'s dense
   per-second GPS samples (confirmed present across the real backfilled dataset) are the
   raw material for this — no new ingestion needed, just a segment-matching layer over
   existing `ActivitySample` data.
2b. **Semantic regions/zones over a backend spatial grid** (added 2026-08-30,
   from a real brainstorming session — see `running-route-planner/docs/
   local_running_graph.md`'s "Regions and gates" section for the fuller data-model
   treatment): a hard architectural split between backend representation and
   user-facing concept. Internally, exploration/novelty state can live on a
   grid/hex-cell layer (cheap, uniform, easy to compute over) — but the user should
   never have to think in cells. The user-facing layer is named, human-meaningful
   regions (neighborhoods, subdivisions, parks, trail systems), each mapping to a
   set of backend cells/segments, editable/redefinable independently of the
   underlying map representation. Route generation should be able to constrain by
   region: stay entirely within region A, use only regions A+B, exclude region C,
   prefer routes that enter a new region. **Region gates/chokepoints** are a
   related first-class concept worth building alongside regions, not after: some
   neighboring areas connect through only one or two practical pedestrian access
   points (the only sidewalk link between two subdivisions, a bridge, a marked
   crossing, a trail entrance) — model a gate as a specialized `Transition` (see
   the Local Running Graph doc's existing Transition object) that additionally
   carries accessibility/inconvenience/safety/confidence, since a gate is exactly
   where a hard constraint (impassable) or a large soft cost (unpleasant but legal)
   is most likely to live.
3. **Shade, cheapest-first**: tree-canopy coverage (or another open spatial dataset) as
   a proxy before anything involving building footprints + sun position, before
   anything involving LiDAR/actual shadow casting. Each step is a real, separate
   project; don't skip ahead.
4. **Asymmetric route-distance risk / escape valves**: given this repo's
   `conservative_estimate`, size a base route to that length, then design optional
   add-on loops, cutoffs, branches, or a skippable final neighborhood loop so prediction
   error doesn't strand the runner short or force an awkward early finish.
5. **Workout-aware constraints**, refined 2026-08-30 into three explicit tiers (not
   just "hard vs. soft" — a real third category, run-specific preference, was missing
   from the original framing):
   - **Hard constraints** (filtered out of the graph *before* optimization runs, so
     the search never even considers them a valid route component — never as a
     soft-scored-down option): never cross a highway, never use a known
     unsafe/non-pedestrian edge, never use a topologically-impossible sidewalk
     transition.
   - **Soft constraints** (real costs the optimizer weighs, can be overridden by
     other route quality): strongly avoid unpleasant crossings, strongly avoid
     retracing (see the new retrace-tracking item below), prefer continuous
     sidewalks.
   - **Run-specific preferences** (set per query, not per install): exploratory vs.
     familiar, preferred regions today, avoid a region today, prioritize novelty vs.
     efficiency. This tier is *why* regions (above) need to be a route-search input,
     not just a map annotation.

   Recovery/easy workouts still want smooth surfaces, shade, low traffic, few
   intersections; threshold/tempo wants long uninterrupted stretches, few
   stoplights; intervals need enough uninterrupted distance/time per rep; hills
   intentionally seek grade; fartlek tolerates/benefits from varied terrain — but
   all of that is now understood as *soft* weighting, layered on top of the hard
   filter, not a single flat priority list.
5b. **Intra-run retrace/overlap as a first-class, controllable metric** (added
   2026-08-30): `running-route-planner`'s `Route.retrace_pct` already tracks the
   fraction of a route spent re-walking edges also used on the other leg — the
   brainstorm's ask is to make this a real, tunable dimension rather than just a
   reported-but-unranked-on fact (already flagged as the natural first scoring
   objective in that repo's own `models.py`). Specifically: track it by real
   underlying pedestrian segment (not just "does the geometry cross itself"),
   support a real range of tolerance (hard no-retrace, strongly avoid, tolerate a
   small amount, allow freely), and consider explicitly permitting more overlap
   near the start/end of a run (leaving/returning to a fixed start point often
   forces some) while penalizing it more heavily mid-route. Useful both as an
   optimization objective and as a user-facing advanced-control slider (see item 6
   below). Track alongside `retrace_pct`: number of distinct repeated segments,
   longest single repeated stretch.
6. **Multiple candidate routes / personas**, refined 2026-08-30 with an explicit
   two-tier control model: Conservative, Balanced, Efficient, Explorer, Comfort,
   Workout — a Pareto frontier or diverse candidate set, not one "optimal" route.
   Store the concept even before all personas are implemented. The real refinement:
   distinguish **algorithmic/advanced controls** (retrace tolerance, hard vs. soft
   constraint strictness, safety strictness, allowable crossing types — set once,
   rarely touched) from **run-intent controls** (familiar↔exploratory,
   comfort↔novelty, efficient↔adventurous, stay-local↔explore-farther — adjusted per
   run). The UI should favor presets/personas that bundle sensible defaults for both
   tiers, with fine-grained sliders available but not surfaced by default.
7. **"Shroud of War" exploration mode**, expanded 2026-08-30 with a concrete first
   version and a richer state model from the same brainstorming session: the route
   engine may compute a full route internally; what's *shown* to the user in the
   hidden region is a separate, smaller thing — an entry point, an exploration
   budget ("~1.8 miles / 20 minutes before the rendezvous point"), and a rendezvous
   point, with the actual path deliberately withheld. Post-run GPS reveals what was
   actually explored.

   A basic first version doesn't need sophisticated mechanics: divide space into
   cells (the same backend grid regions sit on top of, per item 2b), mark cells
   visited from completed Garmin GPS traces, store last-visited timestamps, render
   unexplored/stale cells with a fog overlay. The goal of v1 is just a map that
   *feels alive*, not a full game system. Exploration state should be continuous,
   not binary: never visited → recently visited → familiar → fading/stale →
   effectively re-fogged after long enough. Once this state exists, route
   generation can use it directly as an objective: maximize newly-uncovered cells,
   maximize stale/faded cells revisited, favor unfamiliar segments, or deliberately
   stay within familiar territory — which is the concrete mechanism behind the
   familiar↔exploratory run-intent control in item 6.

   This exploration/visit state is the same underlying data a broader
   "place-memory" model would need (first/last visited, visit count, familiarity,
   recency, confidence) — see `running-predictor/docs/gamification.md`'s "Memory as
   the shared primitive" section for the fuller architectural framing of that idea,
   which spans both route generation (this repo's concern) and the reward/discovery
   layer (that repo's concern, and ultimately `life-gamification-engine`'s).
8. **Learned route preferences**: which suggested route gets picked, which get
   rejected, where the user deviates, which segments are repeatedly preferred/avoided.
   Simple preference weighting/logging is enough to start — no ML required initially.

## Explicitly out of scope until a concrete need appears

Reinforcement learning for route preferences, actual shadow-casting simulation, and
anything else the roadmap.md EXPERIMENTAL tier flags as "much later" — per this
project's standing principle, resist building the sophisticated version before the
simple one has proven insufficient.
