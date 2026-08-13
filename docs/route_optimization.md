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
3. **Shade, cheapest-first**: tree-canopy coverage (or another open spatial dataset) as
   a proxy before anything involving building footprints + sun position, before
   anything involving LiDAR/actual shadow casting. Each step is a real, separate
   project; don't skip ahead.
4. **Asymmetric route-distance risk / escape valves**: given this repo's
   `conservative_estimate`, size a base route to that length, then design optional
   add-on loops, cutoffs, branches, or a skippable final neighborhood loop so prediction
   error doesn't strand the runner short or force an awkward early finish.
5. **Workout-aware constraints**: hard constraints vs. soft preferences vs.
   context-dependent weights (not hard-coded per-workout-type recipes). Recovery/easy:
   smooth surfaces, shade, low traffic, few intersections. Threshold/tempo: long
   uninterrupted stretches, few stoplights. Intervals: enough uninterrupted distance/time
   per rep (a 6×3-minute workout shouldn't route through a dense intersection cluster
   mid-rep). Hills: intentionally seek grades. Fartlek: can tolerate/benefit from varied
   terrain.
6. **Multiple candidate routes / personas**: Conservative, Balanced, Efficient,
   Explorer, Comfort, Workout — a Pareto frontier or diverse candidate set, not one
   "optimal" route. Store the concept even before all personas are implemented.
7. **"Shroud of War" exploration mode**: the route engine may compute a full route
   internally; what's *shown* to the user in the hidden region is a separate, smaller
   thing — an entry point, an exploration budget ("~1.8 miles / 20 minutes before the
   rendezvous point"), and a rendezvous point, with the actual path deliberately
   withheld. Post-run GPS reveals what was actually explored. Exploration states: never
   explored, explored historically, explored recently, hidden again after enough time,
   partial grid discovery.
8. **Learned route preferences**: which suggested route gets picked, which get
   rejected, where the user deviates, which segments are repeatedly preferred/avoided.
   Simple preference weighting/logging is enough to start — no ML required initially.

## Explicitly out of scope until a concrete need appears

Reinforcement learning for route preferences, actual shadow-casting simulation, and
anything else the roadmap.md EXPERIMENTAL tier flags as "much later" — per this
project's standing principle, resist building the sophisticated version before the
simple one has proven insufficient.
