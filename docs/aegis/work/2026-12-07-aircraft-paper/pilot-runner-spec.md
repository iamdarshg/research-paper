# Approved pilot-runner implementation contract

User approved proceeding after the explanation that the pilot generates three new traceable voxel samples from the completed epoch-3000 model; it is not more training or CFD. The doublecheck tool recorded these six fields in-session but reported no workspace copy, so this is the durable copy.

- **Goal:** tested isolated CPU-only technical runner for exactly three fixed attributable outputs from the pinned prior, decoder and normalization source under sealed pilot protocol v2.
- **Boundary:** runner/tests only under research_programme/release_dec07; new immutable pilot output directory; read external live artifacts without modification. No training, restart, GPU, CFD, publication or upload.
- **Acceptance:** hash/config/shape/finiteness/EMA checks; shared seed17, DDIM20, w1, s_max6, a_floor0.01, one sample per regime; no overwrite/fallback; incremental explicit failures; tested owned-child watchdog and terminal/manifest receipts. Real inference needs at least4GiB free and global heavy-job admission.
- **Failure:** refuse mutation, incompatible source/EMA/whitening, missing dependency and existing outputs. Queue on resource denial before Torch imports. Kill only the task-owned child on timeout/RSS/output-cap violation; preserve partial output, no automatic retry or success conversion.
- **Priority:** host/work preservation and honest attribution before obtaining samples. Poor/empty geometry remains in the record.
- **Non-goals:** performance benefit, distribution-wide realism, steering efficacy or generalization from three examples; expanded training/compute, parameter tuning, model substitution or modification of the sealed protocol.

Implementation baseline: isolated HEAD dbb9ed19ca873c3e5d90508d241f5b1b955dd327; task directories were untracked before this slice. New owner-local analysis tooling; no production model/solver changes or new architecture owner. Strict red/green retained from the user's implementation discipline. Full model execution and independent code review remain separate verification steps.
