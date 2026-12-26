# Bibliography identity audit — December 25, 2026

**Editorial correction only. Publication and scientific acceptance remain on hold.**

Exact pre-edit bibliography Git blob `c1e3cfc2d2f211efe7ae6e02604ace70ce62799e`, SHA-256 `ed1f83a46e57660f1f4899d69a32c1ed6ee7efea3017fe46e1546061131e5096`. The actual metadata-only BibTeX parser returned exit 0 for 45 unique citation keys, 38 unique syntactically valid DOI fields and no missing author, title or year; independent parser reproduced those counts. A syntax pass is not an identity pass.

Direct public [Crossref metadata](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) and [DataCite metadata](https://support.datacite.org/docs/how-do-i-query-the-rest-api-and-whats-in-the-response) returned 34 of 38 DOI records. A second independent check confirmed that four identifiers referred to different titles and first authors; four more returned HTTP 404 through the DOI resolver as well. The latter are unresolved, not proven permanently invalid. Existing journal/preprint-year or name-format differences were not silently changed.

| Citation key | Original identifier | Verified disposition |
|---|---|---|
| roache1994verification | `10.2514/3.12010` | Confirmed different record; identifier removed, intended citation identity still requires verification |
| jameson1995optimum | `10.2514/6.1995-2432` | Confirmed different record; identifier removed, intended citation identity still requires verification |
| steinmetz2022generative | `10.1016/j.cad.2021.103168` | Confirmed different record; identifier removed, intended citation identity still requires verification |
| geier2015cascaded | `10.1016/j.jcp.2015.07.039` | Confirmed different record; identifier removed, intended citation identity still requires verification |
| sosnovik2019neural | `10.1007/s00158-019-02271-x` | HTTP 404 from registry/resolver; omitted broken link; identity HOLD |
| chen2019aerospace | `10.3390/aerospace6120121` | HTTP 404 from registry/resolver; omitted broken link; identity HOLD |
| oh2019deep | `10.1007/s00366-018-0664-z` | HTTP 404 from registry/resolver; omitted broken link; identity HOLD |
| wang2023physics | `10.1016/j.paerosci.2022.100868` | HTTP 404 from registry/resolver; omitted broken link; identity HOLD |
| premnath2009cascaded | `10.1103/PhysRevE.80.036702` | Exact registry title restored; identifier, authors, journal, volume, issue, article number, year and all other fields unchanged |

Source correction commit `345bf2a05057a53e5879c6f7965895c612fc93ff`; exact remote new bibliography blob `0dce7d552e11900d2ce73f2798994fd43d7a0a0a`; candidate SHA-256 `5c1a5356efd769f0b076d592dfc1db8a5dc993c1dd9fc9303bc36f00a84ea5da`.

Independent diff: nine lines removed, one added; 45 keys/types/author/year/other fields retained. Candidate metadata-only BibTeX parser exit 0, 45 ordered keys, 30 remaining DOI fields. This is eight link removals and one exact title correction, **not** eight complete citation validations. No replacement scientific sources or scientific claims were evaluated.

Evidence: structural audit receipt SHA-256 `b7fd92bad1778d436a893dbd6be6dafb57676ecb28d23367526a53617536b73f`; public registry audit receipt SHA-256 `8c01838642c913a6f8b3cf788d48c79fb4396ddd5e710e89c04138894141c0ac`.

Remaining: the eight intended citation identities and relevant claim-evidence checks are still OPEN. Keep all prior publication, scientific and page-quality holds. No external submission authorized.

The existing [internal PDF build](https://github.com/iamdarshg/research-paper/actions/runs/51696167117) succeeded for the correction commit. The Git comparison to its immediate generated-PDF head showed only `paper/research-paper.pdf` changed. The new PDF's visual review is separate; do not carry forward the prior PDF hash or render verdict.

## Fresh rebuilt PDF verification

Build job 159806247771 actually checked out the bibliography correction commit, ran BibTeX twice on `references.bib`, and pushed generated-PDF commit `32c83ab`. Independent verification reproduced the new artifact 17812483761 ZIP SHA-256 `0c3eaf074ed765df95d60d9b14d53d08b94afc28cc8a9a052f6545dd27eff525`, raw PDF SHA-256 `73efb66ea59c6066f47020becae018ae2d36d127d97dbe037df95ffb87119549` and Git blob `beaee8851e24579af604df901e166419df20fc14`. The exact new artifact differs in bytes from the previous PDF but all 14 page rasters at the audit resolution and extracted text are identical. Both PDFs contain zero URI annotations; none of the eight removed identifiers was visible in either extracted document. The corrected title's key is not cited by the six included manuscript sections. This supports a metadata-only source correction rather than a visible PDF change; it does not establish an independent style-level rendering test.

Mechanical comparison receipt SHA-256: `96953cbda0ecc4bcf7332efd04f4f47fe405f47018ac84eb26893b65ba79f5c9`. Existing [unit test workflow](https://github.com/iamdarshg/research-paper/actions/runs/51696167180) completed successfully with 605 passed, 41 skipped and 5 warnings. These software tests and byte checks do not resolve the remaining citation identities or scientific acceptance. The sparse page 14 remains unchanged and OPEN.

## Active citation-use check

The six manuscript sections included by `paper/main.tex` were scanned for citation-key occurrences at the correction commit. Six of the eight unresolved-identity keys occur in included manuscript sections; two were not found. This is a source-level usage fact, not evidence of support or relevance. Unresolved entries must not be silently considered validated simply because the DOI field is absent. No related or replacement reference was inferred from similar search results. Exact-title searches for the previously unresolvable works did not establish a reliable identity; one search was rate-limited and remains incomplete.

## One exact intended identity recovered

A subsequent title/author/venue identity search located the matching Patrick J. Roache record, independently confirmed via the [DOI registry](https://doi.org/10.2514/2.457): *Verification of Codes and Calculations*, AIAA Journal, 1998, 36(5), 696–702. The previous year, volume, issue and page range were incorrect. The citation key remains unchanged for compatibility. Correction commit `23404881db6c2741df73722287d0076de314f038`, exact new bibliography blob `8a7b14aedca3f18c3282bf0aa15cb89944eb7ae8`, candidate SHA-256 `8f0a3422ea2cf4e604ca2866acd51922b3c1514eb50b0ec89a12ac7517b0209b`. Independent diff confirmed exactly one bibliographic entry changed, all 45 keys retained, parser exit 0, 31 DOI fields. The Roache identity is now resolved; the other seven remain HOLD (six used in included manuscript sections). No other related work was substituted.

Fresh [PDF build](https://github.com/iamdarshg/research-paper/actions/runs/51697153577) succeeded; artifact 17812993315 ZIP SHA-256 `34e9c4966ca4246205178e845cf7f1ec167ff953705d363dbf2c0e8822ce5f34`, raw PDF SHA-256 `cfde26f27bde9c17381710ad80434e013cba87750e746cffb41698034efeb9cb`. The 14-page extracted text and mechanical raster are unchanged compared with the prior fresh PDF, consistent with the uncited entry. [Unit-test workflow](https://github.com/iamdarshg/research-paper/actions/runs/51697153638) succeeded, 605 passed, 41 skipped, 5 warnings. The separate capacity-report workflow failed because a clean branch attempted to push after concurrent main advancement; this is an automation issue, not accepted as a passing test. Scientific, content and publication holds remain.

## Corrected CI no-op race

The previous capacity-report workflow run 51697153574 failed after reporting `nothing to commit, working tree clean`; the unconditional push was rejected after another job advanced main. The generic workflow was corrected at commit `7b79b5f1c78a1225abd1aaefa6723977d91b8d6b` to skip a clean staged diff, distinguish inspection failures from actual changes, and preserve real commit/push errors. Isolated bare-Git regression reproduced the previous failure and independently passed 6/6 cases. The actual [subsequent workflow run](https://github.com/iamdarshg/research-paper/actions/runs/51697845781), job 159811796937, succeeded; its Commit Results step emitted `No changes to commit; skipping push`. This confirms the deployed clean-path guard runs; no guarantee of all concurrent Git races or scientific validation is implied.


## Second exact intended identity recovered, 12:42 IST

The separately assigned bibliography reviewer identified the matching Ivan Sosnovik and Ivan Oseledets 2019 paper. The [publisher article](https://doi.org/10.1515/rnam-2019-0018) and [journal issue](https://www.degruyterbrill.com/journal/key/rnam/34/4/html) independently establish the exact title, authors, publication year, journal, volume 34, issue 4 and pp. 215–223. The prior journal/volume/issue/pages/publisher were incorrect. Corrected only those fields and the DOI, retaining all 45 citation keys and the title/author/year. GitHub independently read back exact commit `8add76617f0153f25d9c598847a8ad74d7320bd2` and bibliography blob `ea9fea39d86425e11fb47e23fa63cc766c2749e4`. Six other intended identities remain HOLD. This is identity metadata only, not scientific validation. Fresh CI/PDF outcome remains pending.


## Third exact identity recovered, 16:47 IST

The Jameson entry's exact title and author match the [NASA report catalogue](https://ntrs.nasa.gov/citations/19950005464) and [Texas A&M institutional bibliography](https://scholars.library.tamu.edu/vivo/display/n582327SE). Both identify the work as a 1994 report, not the previously listed 1995 conference proceedings. NASA identifies NASA-CR-195882 and RIACS-TR-94-17. Corrected bibliographic metadata and entry type only, retained all 45 keys and exact title and author. Main commit `7d6600fd31cf09b3b25beaf0d06b932cffa15958`; independently re-read bibliography blob `c91b92f55fb25dd669cdff8f620297aab830770b`. Five other identities remain HOLD. An Oh candidate matches all five authors and year in the KAIST institutional bibliography and author lab list but has a different title and venue, so it remains a candidate rather than an exact identity. No technical claim or publication acceptance is implied.

## Independent metadata locator follow-up, December 26, 2026

Exact main `47141b718aa2ed394ae0434ee66bcb96028511da`, bibliography blob `c91b92f55fb25dd669cdff8f620297aab830770b`. The following additional registry metadata contradictions constrain the existing HOLD entries; they do not supply replacement references:

- `geier2015cascaded`: the claimed volume 300, pp. 516-542 overlaps the independently registered pp. 533-573 of a different article ([Crossref record](https://api.crossref.org/works/10.1016/j.jcp.2015.07.058)).
- `steinmetz2022generative`: article number 103168 is registered in volume 144, not claimed volume 145, with different authors and title ([Crossref record](https://api.crossref.org/works/10.1016/j.cad.2021.103168)).
- `chen2019aerospace`: the article numbered 121 is registered in issue 11, not claimed issue 12, with different authors and title ([Crossref record](https://api.crossref.org/works/10.3390/aerospace6110121)).
- `oh2019deep`: the previously noted five-author candidate is independently confirmed by [Crossref](https://api.crossref.org/works/10.1115/1.4044229), but its title and venue differ from the entry. It remains a candidate, not a verified identity.

All five remaining identities, including `wang2023physics`, remain HOLD. Nothing changed in the bibliography, manuscript, scientific claims, or release disposition.

### Additional publisher-locator cross-check (26 December 2026)

- `oh2019deep`: the asserted 2019 journal locator, *Engineering with Computers* 35, pp. 1279–1293, overlaps the registered article by Sumit Kumar, Ghanshyam G. Tejani and Seyedali Mirjalili, volume 35(4), pp. 1269–1296, DOI [10.1007/s00366-018-0662-y](https://doi.org/10.1007/s00366-018-0662-y). The [publisher's issue contents](https://link.springer.com/journal/366/volumes-and-issues/35-4) and independent [Crossref record](https://api.crossref.org/works/10.1007/s00366-018-0662-y) corroborate the locator conflict. This is **not** a replacement citation or evidence of the intended work. Identity remains HOLD; bibliography and manuscript unchanged.
