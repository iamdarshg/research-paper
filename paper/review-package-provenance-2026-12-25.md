# Source-to-PDF package provenance — December 25, 2026

**Review-only / publication remains on hold.** This record verifies the identity of an existing generated PDF. It does not verify scientific claims, underlying research evidence, page quality, or publication readiness.

| Evidence | Exact identity / observed result |
|---|---|
| Corrected source commit | `21d832c4637a61f5e330f8249ca873658d1197ee` |
| PDF-only commit | `e00663c18c754ab080bc83d11f6d5bf9c5dc3be1` |
| Git compare | One commit ahead, zero behind; only `paper/research-paper.pdf` modified |
| Main manuscript source blob (both commits) | `3a8041749c0e1acb0728846d6a42399aada0f3fd` |
| Introduction source blob (both commits) | `780df4a60e5a5f72a99742f5b27db20770d8204a` |
| [Build PDF workflow](https://github.com/iamdarshg/research-paper/actions/runs/51689013157) | Success; job 159782567991 checkout, rename, commit and artifact upload steps succeeded |
| Artifact | 17810213166, `research-paper-pdf`; 957,527 archive bytes |
| Actual downloaded ZIP SHA-256 | `f57d2af3048af3bb36a961c8556d0b6d60e05dae7aac153f0415edc92d1b45ff` (matches Actions digest) |
| ZIP member | Exactly one `research-paper.pdf`; 1,045,553 uncompressed bytes |
| Raw PDF SHA-256 | `e166aae6b7318f6a67a2a212d9f84d8e875e6fabe2d82b407aeae85891150dee` |
| Independently computed PDF Git blob | `88c2b370f03fb4903ef202057e10a5539c4e2db1`, matching committed PDF |
| [Unit-test workflow](https://github.com/iamdarshg/research-paper/actions/runs/51689013231) | 605 passed, 41 skipped, 5 warnings; software-test result, not scientific validation |

Verification was limited to Git metadata, workflow metadata, archive identity and byte hashing without inspecting the PDF contents. The ZIP digest and raw PDF Git blob were calculated separately; neither is inferred from the other. Source-to-generated-artifact identity is supported for this exact revision only.

Remaining gates: independent page/content review and all existing scientific/evidence/publication acceptance gates. Absent evidence remains FAIL/HOLD. Do not infer these gates passed from a PDF build or a matching file hash. No external submission or publication is authorized.

## Independent mechanical render review

The identical PDF was independently rendered at 398 × 515 pixels per page. All 14 pages rendered, were nonblank, and all extracted text-block bounds fell inside the corresponding page. The mechanical render receipt SHA-256 is `e7804b5c4b85040aee359fe38d830b5bdee5891be29e396b8713764bcf626322`.

**New layout issue, OPEN:** page 14 contains just the two-line running heading and one three-line numbered reference; nonwhite pixel fraction 0.00519. The final bibliography tail is unusually sparse. This finding is not an instruction to change journal template geometry or delete a citation. Full aesthetic/legibility review, correction and verification remain open; no scientific or publication gate is passed by this mechanical check.
