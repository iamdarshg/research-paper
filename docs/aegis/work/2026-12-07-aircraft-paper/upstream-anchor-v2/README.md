# Bounded upstream identity/label anchors

Source repository commit: `375810970100ccd9626ee2e08f2b8b332afd32cd`, verified from the upstream main reference at capture. This packet contains only small public JSON examples, not CAD archives or model weights.

[Capture receipt](<receipt.json>) records 30 requested JSON responses from 15 illustrative examples, each limited to64KiB, total limit2MiB and wall limit90seconds. Actual captured bytes509,599; all30 responses succeeded. Every response URL, byte count and SHA256 is retained.

The examples were matched to the local frozen manifest by the full `design_spec.name`, with complete structured-specification and performance comparisons. The current tested analyzer deduplicates aliases and retains mismatches rather than silently choosing a favorable record. Canonical generated analysis is [in the release package](<../../../../../research_programme/release_dec07/generated/upstream-anchor-v2/anchor-analysis.json>).

Results: six distinct matched designs, six exact structured-specification matches,96/96numeric fields exact. There are seven matching illustrative-folder rows because two examples name the same design. These are selected convenience anchors, not independent random samples or validation of all2,000local manifest rows. They do not validate CAD-to-voxel transforms, units in every field, upstream physics or mission performance.

A preliminary same-folder comparison of `design_14` disagreed numerically because the internal names differed: local `design_1008_67ace7c924c94c2a8d63f7372a6f0749_s` versus upstream illustrative `design_10054_c28152b452e64121969debf230093c2e_s`. The name mismatch disqualifies it as a same-design anchor. It is not evidence that the local labels are corrupted. Its intermediate records are preserved in the separate v1 packet.

Reproduction uses the standard-library `summarize_upstream_anchors(local_rows, upstream_examples)` API in the release analyzer, after checking response/local-manifest hashes. Each upstream example contains `folder`, its decoded `design_low_level.json` as `design_spec`, and `output.json` as `performance`; local rows are the frozen manifest records. The source-derived LaTeX macros use the returned unique-design and numerical-field counts, not constants copied into prose.
