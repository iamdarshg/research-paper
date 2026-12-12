# Fresh-checkout verification

| Evidence | Recorded value |
| --- | --- |
| commit | `19c3294bb3ba4b0e04b0d51b522584bbe6d98a5a` |
| Linux | [GitHub Actions run 48528450553](https://github.com/iamdarshg/research-paper/actions/runs/48528450553), verify job 149089275547 |
| Windows | Independent clean-checkout log for the same commit |

| Linux check | Observed result |
| --- | --- |
| Pinned numbers | 155 values and 27 semantic predicates verified |
| Deliverables count audit | Passed; 326 tests collected |
| Topology self-test | 29/29 passed |
| Analysis self-test | 31/31 passed |
| Research suite | **286 passed, 39 skipped**, one failure |
| Manuscript build gate | Not run because the test suite failed |

The Windows run independently recorded the same test totals. The one failure on both runners was the check that the previous version of this document cited an older code and test tree. This document records the failure rather than calling either run green. Why the tests skip: the clean checkout does not ship the checkpoints and other required inputs for artifact-dependent exercises. These are not suppressed failures.

**Can.** A clean clone can re-run the pinned checks against the committed evidence.

**Cannot.** Those checks cannot reproduce the unshipped training inputs or establish convergence of the solver runs. Checkpoint digests are not proof of what the weights compute. This record does not claim byte-identical PDF output, and the manuscript gate was not run here.
