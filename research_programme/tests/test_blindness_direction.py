"""Two guards for issue #53's items 2 and 3.

Item 3 was a direction word that contradicted its own numbers. The prose said the
topological-signal/accuracy-cost ratio *falls* from 2.5e3 to 9.7e3 while the same sentence
printed both figures. The cause was that the direction was chosen from a quantity that is
identically 1.0 (loss divided by removed fraction is the blindness identity itself), so the
comparison never varied. A prose fix alone would not stop that from recurring, so the
direction is now asserted against the artefacts it is derived from.

Item 2 was a family error. Proposition 1 is a non-identifiability statement about metrics
obtained by *thresholding* a prediction into hard counts. Soft, probability-valued scores do
not factor through those counts, so the proposition does not cover them, and the paper must
say so rather than listing BCE alongside accuracy and IoU. The witness below is the proof:
two confidence maps that threshold to exactly the same hard counts, and whose soft BCE
differs by nearly two orders of magnitude.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")


def _load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------- item 3: the direction
def test_the_signal_cost_ratio_rises_with_grid_refinement():
    """The paper says the ratio rises 2.5e3 -> 9.7e3. Assert that, from the artefacts.

    `blindness_full.json` holds the 32^3 slit rows keyed by width as strings; the 48^3 file
    holds the same shape under `slit`. Both record `acc`, and the ratio in the prose is
    1/acc_loss, i.e. 1/(1 - acc). The test recomputes both ends rather than trusting either.
    """
    lo = _load("blindness_full.json")["1"]
    hi = _load("blindness_full_48.json")["slit"][0]

    loss_lo = 1.0 - lo["acc"]
    loss_hi = 1.0 - hi["voxel_accuracy"]

    # The stored loss, where present, must agree with the loss recomputed from accuracy.
    if "acc_loss" in lo:
        assert math.isclose(lo["acc_loss"], loss_lo, rel_tol=1e-9), (
            "the stored acc_loss disagrees with 1 - acc: %r vs %r"
            % (lo["acc_loss"], loss_lo))

    ratio_lo = 1.0 / loss_lo
    ratio_hi = 1.0 / loss_hi

    assert math.isclose(ratio_lo, 2.5e3, rel_tol=0.05), (
        "the 32^3 signal/cost ratio is %r, and the prose rounds it to 2.5e3" % ratio_lo)
    assert math.isclose(ratio_hi, 9.7e3, rel_tol=0.05), (
        "the 48^3 signal/cost ratio is %r, and the prose rounds it to 9.7e3" % ratio_hi)

    # The claim is directional and this is the assertion that keeps the prose honest.
    assert ratio_hi > ratio_lo, (
        "the prose says the ratio RISES from 32^3 to 48^3, but the artefacts give "
        "%r -> %r" % (ratio_lo, ratio_hi))

    # Both grids must lose connectivity completely, or the ratio is not measuring blindness.
    assert lo["single"] == 0.0, "the 32^3 slit left a connected shape: %r" % lo["single"]
    assert hi["frac_single"] == 0.0, "the 48^3 slit left a connected shape: %r" % hi["frac_single"]


def test_the_accuracy_loss_shrinks_while_the_topology_does_not():
    """The mechanism, not just the direction: the loss falls and the component count does not.

    This is what makes the ratio rise. If a later re-run made the slit a larger fraction of
    the grid, or stopped breaking connectivity, the direction would come from somewhere else
    and the paragraph's explanation would be wrong.
    """
    lo = _load("blindness_full.json")["1"]
    hi = _load("blindness_full_48.json")["slit"][0]

    loss_lo = 1.0 - lo["acc"]
    loss_hi = 1.0 - hi["voxel_accuracy"]
    assert loss_hi < loss_lo, (
        "the accuracy loss must fall as the grid refines (same one-voxel cut, larger grid), "
        "but it went %r -> %r" % (loss_lo, loss_hi))

    # Component count change is exactly one either way: a single cut on a single component.
    assert lo["single"] == hi["frac_single"] == 0.0


# --------------------------------------------------------------- item 2: the family error
def _hard_counts(pred, target, thr=0.5):
    """Thresholded TP/FP/FN/TN. Every count metric is a function of these four numbers."""
    tp = fp = fn = tn = 0
    for p, t in zip(pred, target):
        b = 1 if p >= thr else 0
        if b and t:
            tp += 1
        elif b and not t:
            fp += 1
        elif not b and t:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def _bce(pred, target, eps=1e-12):
    total = 0.0
    for p, t in zip(pred, target):
        p = min(max(p, eps), 1.0 - eps)
        total -= t * math.log(p) + (1 - t) * math.log(1 - p)
    return total / len(pred)


def test_hard_counts_cannot_see_confidence_that_soft_bce_can():
    """The witness Prop. 1 needs in order to be scoped correctly.

    Two confidence maps with identical thresholded predictions, therefore identical values of
    every count metric, and a soft BCE that differs by far more than rounding. So a statement
    about the count family says nothing about probability-valued scores, and the paper must
    not list BCE as covered.
    """
    target = [1, 1, 1, 0, 0, 0, 0, 0]

    # Both threshold to 1,1,1,0,0,0,0,0 at 0.5: perfect hard predictions.
    confident = [0.999, 0.998, 0.997, 0.001, 0.002, 0.003, 0.001, 0.002]
    hesitant = [0.501, 0.502, 0.503, 0.499, 0.498, 0.497, 0.499, 0.498]

    counts_conf = _hard_counts(confident, target)
    counts_hes = _hard_counts(hesitant, target)
    assert counts_conf == counts_hes, (
        "the witness requires identical hard counts, got %r vs %r" % (counts_conf, counts_hes))
    assert counts_conf == (3, 0, 0, 5), (
        "the witness should be a perfect hard prediction: %r" % (counts_conf,))

    # Identical hard counts imply identical accuracy, IoU, Dice, precision, recall, F1.
    acc_conf = (counts_conf[0] + counts_conf[3]) / len(target)
    assert acc_conf == 1.0

    bce_conf = _bce(confident, target)
    bce_hes = _bce(hesitant, target)

    # Far apart, and in the direction a reader would expect: confidence is rewarded.
    assert bce_hes > 50 * bce_conf, (
        "soft BCE must separate what hard counts cannot: confident %r vs hesitant %r"
        % (bce_conf, bce_hes))


def test_the_manuscript_scopes_proposition_one_to_the_count_family():
    """The prose must carry the scope, not just the test.

    Pinning the behaviour in code is useless if the sentence still claims the opposite, so
    this reads the rendered source and requires the three-way distinction to be present: the
    thresholding definition, the non-identifiability reading, and the descriptor suite being a
    different object that is treated separately.
    """
    tex = os.path.join(PROG, "manuscript", "main.tex")
    with open(tex, encoding="utf-8") as f:
        body = f.read()

    assert "nearly invisible to the count metrics" in body, (
        "the heading must name the count metrics, not 'every standard metric'")
    assert "invisible to every standard metric" not in body, (
        "the overbroad heading is back")

    flat = " ".join(body.split())
    assert "does not factor through the hard counts and is not covered" in flat, (
        "Prop. 1 must state that soft scores are outside its scope")
    assert "non-identifiability" in flat, (
        "Prop. 1 must be described as a non-identifiability result rather than invariance")