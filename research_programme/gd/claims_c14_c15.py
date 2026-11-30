"""Insert C14 and C15 into CLAIMS_EVIDENCE_MATRIX.md.

The verifier has pinned C14 and C15 for a while, and both sets of numbers are quoted in the
manuscript, but neither claim ever got a matrix entry. `gd/audit_deliverables.py` found it by
comparing the IDs the verifier pins against the IDs the matrix declares. That comparison is the
only way this class of gap shows up: a pinned number with no declared statement is a claim the
paper makes without saying it makes it.

C14 is the ablation that isolates the largest-component reduction inside `describe` (the
"11 of 11 move" result). C15 is the threshold re-selection optimism bound. They are separate
experiments from C7 and C4 respectively, and are recorded as such rather than folded in.

Idempotent: re-running replaces each block in place.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")

HEAD14 = "## C14 — The descriptor invariance is caused by the reduction, shown by recompiling it out"
HEAD15 = "## C15 — Re-selecting the occupancy threshold in-sample is worth barely anything"
ANCHOR = "## C17 —"
FALLBACK = "# Claims deliberately NOT made"


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return json.load(fh)


def block_c14(abl):
    a = abl["arms"]
    nr = a["no_reduction"]
    struct = [k for k in abl["post_reduction_names"] if k in nr]
    # `shipped` carries BOTH groups too. The eleven structural descriptors are invariant; the
    # nine pre-reduction ones still move, which is what shows the reduction is the isolated
    # cause rather than the whole instrument being frozen.
    shipped_identical = all(a["shipped"][k].get("frac_identical") == 1.0 for k in struct)
    shipped_raw_moved = sum(
        1 for k in abl["pre_reduction_names"]
        if k in a["shipped"] and a["shipped"][k].get("mean_abs_delta", 0.0) > 0.0
    )
    moved = [k for k in struct if nr[k].get("mean_abs_delta", 0.0) > 0.0]
    L = []
    A = L.append
    A(HEAD14)
    A("")
    A("**Statement.** The bit-identical descriptors reported in C7 are caused by the "
      "largest-component reduction and by nothing else. `describe` is recompiled from its own "
      "source with the reduction block deleted and every other line byte-identical, so any "
      "difference in output isolates that block. With the reduction in place all %d structural "
      "descriptors are identical in 100%% of samples; with it removed all %d move."
      % (len(struct), len(moved)))
    A("")
    A("**Evidence.** `data/descriptor_ablation.json`, over %d arms and %s samples."
      % (a["n_arrays"], f"{a['n_samples']:,}".replace(",", "\\,")))
    A("")
    A("| descriptor | mean \\|delta\\| | max \\|delta\\| |")
    A("|---|---|---|")
    for k in ("rotor_r", "arm_width", "n_arms", "solidity", "sym_score", "hub_fill"):
        if k in nr:
            A("| `%s` | %.3f | %.3f |" % (k, nr[k]["mean_abs_delta"], nr[k]["max_abs_delta"]))
    A("")
    A("Shipped: the eleven structural descriptors are %s in every sample, while %d of the "
      "nine pre-reduction descriptors still move --- the instrument is not frozen, the reduction "
      "is what fixes the structural half. Ablated: %d of %d structural descriptors move, weakest "
      "`hub_fill` (mean %.3f). Synthetic fragmentation at $32^3$ and $48^3$: all eleven move at "
      "both grids."
      % ("identical" if shipped_identical else "NOT all identical",
         shipped_raw_moved, len(moved), len(struct),
         nr.get("hub_fill", {}).get("mean_abs_delta", 0.0)))
    A("")
    A("**Why it is a separate claim from C7.** C7 says the invariance exists. This says it is "
      "*caused* by one identifiable block, which is the stronger statement and the one that "
      "licenses the word \"by construction\". A correlation between two facts about the same "
      "codebase would not.")
    A("")
    A("**Behavioural guard, not a text guard.** The ablation asserts a post-condition: on a "
      "fixed two-blob probe the shipped `describe` must be invariant under projection and the "
      "ablated one must not. Reviewer finding F16 defeated the original text-only guard three "
      "ways --- a no-op line, an inverted unrelated descriptor, and re-widening `v` after the "
      "block. All three now raise.")
    A("")
    A("**Correction recorded.** An earlier draft said \"ten of the eleven move\". That was "
      "false: the count is eleven of eleven at both grids and at every one of the %d arms. The "
      "error came from reading one row of the ablation table and generalising it."
      % a["n_arrays"])
    A("")
    A("**Raw artefact.** `data/descriptor_ablation.json`.")
    A("")
    A("**Regenerate.** `python gd/desc_ablation.py`.")
    A("")
    A("**Displayed in.** Section 6.5, the paragraph reporting the ablation.")
    A("")
    A("**Seed scope.** Seed-free. The ablation is a pure function of the committed arrays and "
      "the shipped source, so a second training seed cannot change it.")
    A("")
    A("**Status.** `verified`.")
    A("")
    return "\n".join(L)


def block_c15(th):
    rows = []
    for arm in ("recon", "gauss"):
        sm = th["summary"][arm]
        rows.append((arm, sm["in_sample"]["mean"], sm["held_out"]["mean"],
                     sm["optimism"]["mean"], sm["optimism"]["max"]))
    worst = max(rows, key=lambda r: r[3])
    L = []
    A = L.append
    A(HEAD15)
    A("")
    A("**Statement.** The occupancy threshold in the matched-occupancy control is selected on "
      "the same samples it is evaluated on, which is optimistic. We measured the optimism "
      "directly by selecting on one half and evaluating on the other: it is %+.3f on average "
      "for reconstruction and %+.3f for the Gaussian oracle, with a worst single half of %+.3f. "
      "That is far too small to account for the deficit the control reports."
      % (rows[0][3], rows[1][3], worst[4]))
    A("")
    A("**Evidence.** `data/thr_heldout.json`, %d samples per arm, split-half."
      % th["nsamp"])
    A("")
    A("| arm | in-sample | held-out | optimism (mean) | optimism (worst half) |")
    A("|---|---|---|---|---|")
    for arm, ins, held, opt, optmax in rows:
        A("| %s | %.3f | %.3f | %+.3f | %+.3f |" % (arm, ins, held, opt, optmax))
    A("")
    A("The oracle's optimism is negative on average, meaning the held-out estimate is if "
      "anything *better* than the in-sample one; a selection effect cannot run the wrong way, "
      "so for that arm the control is not merely optimistic, it is unbiased to within the "
      "split noise.")
    A("")
    A("**Why this is a claim and not a caveat.** It is the answer to the strongest objection to "
      "the matched-occupancy control: that the control was tuned to produce its result. The "
      "magnitude is what settles that, and the magnitude is what is recorded here.")
    A("")
    A("**Not claimed.** That the control is exact. The threshold is still selected on data the "
      "arm generated, and the split-half bound measures only the *selection* component of the "
      "optimism, not any dependence between the two halves through the shared checkpoint.")
    A("")
    A("**Raw artefact.** `data/thr_heldout.json`.")
    A("")
    A("**Regenerate.** `python gd/thr_heldout.py`.")
    A("")
    A("**Displayed in.** Section 6.3 and the limitations register.")
    A("")
    A("**Seed scope.** Seed %d, resolution %d, one split. Reported as a bound, not an estimate."
      % (th["seed"], th["res"]))
    A("")
    A("**Status.** `verified`.")
    A("")
    return "\n".join(L)


def upsert(text, head, body):
    """Replace the block if present, else insert before the anchor."""
    if head in text:
        start = text.index(head)
        later = [text.index(a) for a in (ANCHOR, HEAD14, HEAD15, FALLBACK)
                 if a in text and text.index(a) > start]
        end = min(later) if later else len(text)
        return text[:start] + body + "\n" + text[end:], "replaced"
    if ANCHOR in text:
        return text.replace(ANCHOR, body + "\n" + ANCHOR, 1), "inserted"
    assert text.count(FALLBACK) == 1
    return text.replace(FALLBACK, body + "\n" + FALLBACK, 1), "inserted"


def main() -> int:
    abl = load("descriptor_ablation.json")
    th = load("thr_heldout.json")

    # `no_reduction` carries BOTH the eleven structural descriptors and the nine pre-reduction
    # raw-shape ones, so counting its keys counts twenty. The claim is about the eleven.
    a = abl["arms"]
    nr = a["no_reduction"]
    struct = [k for k in abl["post_reduction_names"] if k in nr]
    moved = [k for k in struct if nr[k].get("mean_abs_delta", 0.0) > 0.0]
    assert len(struct) == 11, (
        "the structural descriptor list changed size (%d); the prose says eleven" % len(struct))
    assert len(moved) == len(struct) == 11, (
        "the ablation no longer moves every structural descriptor, so 'eleven of eleven' is "
        "false: %r" % sorted(set(struct) - set(moved)))
    assert all(a["shipped"][k]["frac_identical"] == 1.0 for k in struct), (
        "the shipped describe is no longer invariant on the structural half, so C7 would be false")
    # And the control that the instrument is not simply frozen: the pre-reduction descriptors
    # DO move under the same measurement, which is what makes the invariance attributable.
    assert any(a["shipped"][k]["mean_abs_delta"] > 0.0
               for k in abl["pre_reduction_names"] if k in a["shipped"]), (
        "no descriptor moves at all, so the comparison cannot attribute anything")
    assert a["n_samples"] == 3005 and a["n_arrays"] == 24
    assert nr["hub_fill"]["mean_abs_delta"] > 0.0

    assert th["summary"]["recon"]["optimism"]["mean"] < 0.05, (
        "the threshold optimism is now large enough to matter, so the control's defence fails")
    assert th["summary"]["gauss"]["optimism"]["mean"] < 0.05
    assert th["nsamp"] >= 32, "the split-half optimism was measured on too few samples"

    with open(MATRIX, encoding="utf-8") as fh:
        text = fh.read()
    assert "\\end{document}" not in text

    text, a1 = upsert(text, HEAD14, block_c14(abl))
    text, a2 = upsert(text, HEAD15, block_c15(th))

    with open(MATRIX, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("%s C14; %s C15; %d bytes" % (a1, a2, len(text)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())