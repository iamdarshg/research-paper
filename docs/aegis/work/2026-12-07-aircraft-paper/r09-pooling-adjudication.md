# R09 pooled-CFD allegation: primary-data adjudication

## Decision

The allegation that a duplicated dash control denominator invalidates the pooled percentages is **not supported**. Do not use it as a manuscript defect. This decision addresses pooling arithmetic only; it does not validate the solver, generated geometry, conditioning, or mission benefit.

## Inspected basis and limits

- Frozen primary input: [aero_score.json](<evidence-v2/research_programme/data/aero_score.json>), SHA-256 `47d87bb31f099c85c867ef4982c8dd9584a01915d4f304bbafcd807a1e76c26e`.
- Existing aggregation implementation: [evidence_audit.py](<../../../../research_programme/release_dec07/evidence_audit.py#L156-L216>).
- Generated manuscript table: [cfd_table.tex](<../../../../research_programme/release_dec07/generated/run004/cfd_table.tex>).
- Actual manuscript [caption and interpretation](<../../../../research_programme/release_dec07/manuscript-working.tex#L93-L99>) identify exploratory older-model results, pooled regimes, lattice-area units, and confounded grid changes.
- Recomputed directly with Python standard-library JSON, grouping, and statistics; did not import the existing analyzer or use its precomputed geometry summaries. No solver, training, or review job was launched. No fresh scientific experiment was performed.

## Recalculation method

Read `cases` and `diagnostics`. Join diagnostics on `(id, grid, seed)`. Retain generated sources `cond` and `uncond`; group on `(source, regime_tag, grid, id)`. Assert that each group has three identical Cd observations and one consistent projected area. Collapse each group to one geometry. Assert a single generated grid. Compute each geometry's `Cd * projected_area_lattice`, then take medians independently for each arm and regime, including ALL across all three regimes. Percentage change is `100 * (conditioned_median / control_median - 1)`.

The 24 generated geometry/grid groups are all at grid 48: four per arm per regime, twelve per pooled arm. Deterministic repeats do not add independent observations.

| Population | C/U geometries | Conditioned Cd median | Control Cd median | Cd change | Conditioned CdA median | Control CdA median | CdA change |
|---|---:|---:|---:|---:|---:|---:|---:|
| dash | 4/4 | 0.19715134927946276 | 0.22972847413295183 | -14.180708323790792% | 32.45861039912739 | 36.43589968456846 | -10.915853100576955% |
| endurance_hover | 4/4 | 0.17844908376574897 | 0.20075975673909296 | -11.113120147051636% | 33.64647664117113 | 39.35165243561745 | -14.497931957953902% |
| long_range_cruise | 4/4 | 0.19951220109648693 | 0.20580871925176963 | -3.0594030117742754% | 37.397144107836496 | 23.819824287950265 | +57.00008386188891% |
| ALL | 12/12 | 0.19651811821813847 | 0.21919507481873057 | -10.345559369591417% | 35.34843261502 | 36.43589968456846 | -2.9846033142116424% |

These round to the existing generated table exactly. CdA uses lattice-area cells, not dimensional area or force.

## Why equal medians do not demonstrate duplication

The pooled control Cd median is 0.21919507481873057, not dash's 0.22972847413295183. The pooled and dash control **CdA** medians coincide. Equality of a statistic is not equality of the underlying population, and is insufficient evidence of copied rows. The implementation selects all twelve control geometries for ALL rather than reusing a dash summary.

## Remaining work

Retain the original reviewer transcript verbatim; annotate the lead-authored ledger with this adjudication. Other reviewer claims remain provisional until checked. The v1 packet did not supply the manuscript and raw CFD records to reviewers, and therefore was not an insulated primary-data manuscript review. Prepare a source-complete, privacy-audited pinned packet before re-review through the authorized OpenCode route. Physical-validation and current-checkpoint sample-lineage gaps remain unresolved; this correction is not a submission GO.
