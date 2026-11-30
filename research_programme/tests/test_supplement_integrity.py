"""The supplement's own generators must not ship placeholders.

Three tables in the shipped supplement read "? & nan & nan & nan" because the generator asked
for row keys the artefacts do not carry and `.get(key, '?')` turned the schema mismatch into a
plausible default. These tests pin the guard and pin the tables that were wrong.
"""
import json
import os
import re
import sys

import pytest

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROG not in sys.path:
    sys.path.insert(0, PROG)

TEX = os.path.join(PROG, "manuscript", "supplementary.tex")

# Keys the artefacts actually carry, so a future edit that invents one fails here rather
# than shipping a column of placeholders.
BLIND_ROW = ["width", "n", "N", "mean_removed_cells", "removed_frac", "voxel_accuracy",
             "accuracy_loss", "ratio_loss_over_removed", "total_false_positives",
             "frac_shapes_single_component", "fp_is_zero", "identity_holds"]
REPAIR_ROW = ["arm", "before", "after", "vol_retained_median", "vol_retained_min",
              "iou_identity_mean", "iou_identity_min", "frac_lose_gt20pct_volume"]
CAPACITY_ROW = ["base", "epochs", "n_params", "seed", "recon_single_mean",
                "recon_single_sd", "oracle_single_mean", "oracle_single_sd",
                "recon_iou_mean", "recon_acc_mean"]


def artefact(name):
    with open(os.path.join(PROG, "data", name), encoding="utf-8") as fh:
        return json.load(fh)


def tables(text):
    """Every tabular/longtable body, as a list of cell lists."""
    out = []
    for m in re.finditer(
            r"\\begin\{(longtable|tabular)\}\{(.*?)\}\s*(?:\n.*?)?\n(.*?)\\end\{\1\}",
            text, re.S):
        cells = [c.strip() for ln in m.group(3).splitlines()
                 if ln.strip() and not ln.strip().startswith(("\\", "%"))
                 for c in ln.strip().rstrip("\\").split("&")]
        out.append(cells)
    return out


def test_the_artefact_keys_are_the_ones_the_tables_read():
    """Pins the three schemas the supplement depends on."""
    bi = artefact("blind_identity.json")
    for grid in bi["grids"].values():
        assert grid["rows"], "a grid carries no rows"
        assert all(set(BLIND_ROW) <= set(r) for r in grid["rows"]), \
            "blind_identity rows lost a key the supplement reads"
    ra = artefact("repair_all.json")
    assert all(set(REPAIR_ROW) <= set(r) for r in ra["rows"]), \
        "repair_all rows lost a key the supplement reads"
    assert isinstance(ra["rows"][0]["before"], dict), \
        "before/after are nested statistic blocks, not scalars"
    assert "frac_single" in ra["rows"][0]["before"]
    ca = artefact("capacity_all3.json")
    assert all(set(CAPACITY_ROW) <= set(r) for r in ca["cells"]), \
        "capacity_all3 cells lost a key the supplement reads"
    assert "pooled" in ca and "corpus" in ca


PLACEHOLDER = re.compile(r"\?+|nan|NaN|None|NoneType|--+")


def placeholder_rows(text):
    """(table_index, complaint) for every row that is mostly placeholders.

    Per-row, not per-table: one fully blanked row in a ten-row table is 10% and slips under
    any table-wide threshold above that. A probe blanking one capacity row returned zero
    complaints under the first, table-wide version of this rule.
    """
    out = []
    for i, m in enumerate(re.finditer(
            r"\\begin\{(longtable|tabular)\}\{(.*?)\}\s*(?:\n.*?)?\n(.*?)\\end\{\1\}",
            text, re.S), start=1):
        n_rows = 0
        for ln in m.group(3).splitlines():
            s = ln.strip()
            if not s or s.startswith(("\\", "%")):
                continue
            vals = [c.strip() for c in s.rstrip("\\").split("&")]
            vals = [c for c in vals if c and not re.fullmatch(r"[\s\-]*", c)]
            if not vals:
                continue
            n_rows += 1
            ph = [c for c in vals if PLACEHOLDER.fullmatch(c)]
            if len(ph) >= 2 and len(ph) / len(vals) > 0.5:
                out.append((i, "%d of %d cells: %s" % (len(ph), len(vals), " ".join(vals)[:70])))
        if n_rows == 0:
            out.append((i, "table has no data rows"))
    return out


def test_no_shipped_table_row_is_placeholders():
    """The failure this file exists for: a compiled table of ? and nan."""
    if not os.path.exists(TEX):
        pytest.skip("supplementary.tex not built")
    with open(TEX, encoding="utf-8") as fh:
        text = fh.read()
    bad = placeholder_rows(text)
    assert not bad, "placeholder rows in the shipped supplement: %r" % (bad,)


def test_the_placeholder_rule_rejects_a_single_blanked_row():
    """A guard that has never refused anything is decoration."""
    if not os.path.exists(TEX):
        pytest.skip("supplementary.tex not built")
    with open(TEX, encoding="utf-8") as fh:
        src = fh.read()
    assert not placeholder_rows(src)
    broken = src.replace("8 & 25 & 103,297 & 0.453", "? & nan & nan & nan", 1)
    assert broken != src, "the substitution did not match; the probe tests nothing"
    assert placeholder_rows(broken), "a single blanked row was not caught"


def plain(text):
    """The text as a reader sees it: strip markup that splits phrases being compared."""
    for cmd in ("emph", "textbf", "texttt", "textit"):
        text = re.sub(r"\\%s\{([^{}]*)\}" % cmd, r"\1", text)
    return " ".join(text.replace("\\_", "_").replace("{,}", ",").split())


def test_the_three_repaired_tables_carry_their_measurements():
    """Each previously-broken table must now show a value only its artefact has."""
    if not os.path.exists(TEX):
        pytest.skip("supplementary.tex not built")
    with open(TEX, encoding="utf-8") as fh:
        flat = plain(fh.read())
    # blind_identity: the identity ratio is exactly 1 at every width, so it must appear.
    assert "1.000000000" in flat
    # capacity: the parameter count of the widest base, and the pooled min/max.
    ca = artefact("capacity_all3.json")
    widest = max(c["n_params"] for c in ca["cells"])
    assert "{:,}".format(widest) in flat
    _pl = ca["pooled"]
    assert "{:.3f}".format(_pl["oracle_single_min"]) in flat
    # repair: at least one arm name, and the five-column header.
    ra = artefact("repair_all.json")
    assert ra["rows"][0]["arm"] in flat
    assert "identity IoU" in flat


def test_the_gate_sentence_quotes_the_pair_and_names_the_survivors():
    """The supplement said 'rejected by all three arms', counting a refused structure floor."""
    if not os.path.exists(TEX):
        pytest.skip("supplementary.tex not built")
    with open(TEX, encoding="utf-8") as fh:
        flat = plain(fh.read())
    assert "rejected by all three" not in flat, \
        "the inflated three-arm count is back"
    gate = artefact("topo_gate.json")
    surviving = [e["emitter"] for e in gate["emitters"] if not e["rejected_by_pair"]]
    attacking = [n for n in surviving if not n.startswith("arm_")]
    assert attacking, "the artefact now has no surviving attacker; rewrite the sentence"
    for name in attacking:
        assert name in flat, "surviving attacker %r is not disclosed" % (name,)
    assert "not su" in flat


def test_the_structure_floor_is_described_as_refused_not_used():
    if not os.path.exists(TEX):
        pytest.skip("supplementary.tex not built")
    with open(TEX, encoding="utf-8") as fh:
        flat = " ".join(fh.read().split())
    # The floor's verdict lives under `summary`, not at the top level -- reading it from the
    # top raised KeyError and would have silently skipped a real check.
    gate = artefact("topo_gate.json")["summary"]
    assert gate["structure_floor_is_usable"] is False
    assert "refused" in flat
