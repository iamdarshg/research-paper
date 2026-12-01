"""P16 and P17 must recompute the two abstract values, not merely restate them.

Both numbers survived the abstract-mutation probe before these pins existed: 0.067
could be changed to 0.068 with nothing objecting, and 0.960/0.91 in the repair
sentence were never read back at all. These tests assert the arithmetic and the
grouping that the sentence means, so a future edit that swaps the grouping fails
here rather than in a manuscript a reader has to catch.
"""
import json
import os

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def test_the_oracle_spread_is_the_sd_of_the_eighteen_cell_means():
    """0.067 is a between-configuration spread, not the pooled draw spread."""
    o = json.load(open(os.path.join(DATA, "oracle_ci.json"), encoding="utf-8"))
    cm = [r["A_posterior"]["mean"] for r in o["rows"]]
    assert len(cm) == 18
    g = sum(cm) / len(cm)
    sd = (sum((x - g) ** 2 for x in cm) / (len(cm) - 1)) ** 0.5
    assert abs(g - 0.570385) < 1e-5
    assert abs(sd - 0.067354) < 1e-5

    # and it is genuinely NOT the pooled spread, which is wider
    pooled = o["pooled_A"]
    assert pooled["n"] == 432
    assert abs(pooled["sd"] - 0.077184) < 1e-5
    assert pooled["sd"] > sd * 1.1, "the pooled spread is materially wider"


def test_the_repair_range_groups_by_sampler_not_by_width():
    """0.96-1.00 is a range over sampler means; grouping by width gives 0.94-0.99."""
    rows = json.load(open(os.path.join(DATA, "repair_all.json"), encoding="utf-8"))["rows"]
    by_s, by_w = {}, {}
    for r in rows:
        parts = r["arm"].split("_")
        by_s.setdefault(parts[-1], []).append(r["after"]["frac_single"])
        by_w.setdefault(parts[1], []).append(r["after"]["frac_single"])
    sm = [sum(v) / len(v) for v in by_s.values()]
    wm = [sum(v) / len(v) for v in by_w.values()]

    assert len(rows) == 24 and len(by_s) == 4 and len(by_w) == 6
    assert abs(min(sm) - 0.958333) < 1e-5, "sampler-grouped low end"
    assert abs(max(sm) - 1.0) < 1e-9, "sampler-grouped high end"
    worst = min(r["after"]["frac_single"] for r in rows)
    assert abs(worst - 0.914062) < 1e-5

    # the two groupings must remain distinguishable: if they ever coincide, the
    # sentence is ambiguous and this test should stop certifying it.
    assert abs(min(wm) - min(sm)) > 1e-3, "groupings coincide; wording is ambiguous"