"""The C3/C4/C5 audit must be able to fail, and its statistics must be right.

`gd/audit_c3c4c5.py` is an adversarial recomputation: it reads raw artefact JSON and
recomputes the numbers the claims matrix cites. Nothing else in the suite exercises it,
so a green suite would say nothing about whether it works. These tests pin three things:

1. the two non-trivial statistics it relies on (exact permutation Spearman, and the
   regularized incomplete beta used to identify the asymptotic t p-value) give known
   answers on inputs whose answers are known independently;
2. the audit actually registers failures -- the three arithmetic defects it claims to
   have found. If the artefact were repaired, `FAILS` would shrink and this test would
   fail, which is the intended direction: the finding is pinned, not the wording;
3. the audit is deterministic, so two runs agree byte for byte. A recomputation whose
   output drifts between runs cannot support a verdict.
"""
import importlib.util
import io
import contextlib
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
SCRIPT = os.path.join(PROG, "gd", "audit_c3c4c5.py")


def _module():
    spec = importlib.util.spec_from_file_location("audit_c3c4c5", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exact_permutation_spearman_matches_a_hand_computed_case():
    """Six points, no ties, perfectly monotone: rho = 1 and p = 2/720.

    The floor of the exact two-sided test is 2/720 because only the identity and its
    reverse attain |rho| = 1; this is the fact the manuscript leans on when it says the
    0.01 Bonferroni level is unreachable at six points.
    """
    mod = _module()
    r = mod.spearman_exact([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])
    assert r["rho"] == pytest.approx(1.0)
    assert r["two_sided"] == pytest.approx(2 / 720)
    # and its mirror is the other tail
    r2 = mod.spearman_exact([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1])
    assert r2["rho"] == pytest.approx(-1.0)
    assert r2["two_sided"] == pytest.approx(2 / 720)


def test_exact_spearman_reproduces_the_cited_rho_for_raw_and_oracle():
    """The two values the report quotes as its own recomputation.

    raw/white: rho = -0.942857 with two-sided inclusive p = 12/720 = 0.016667.
    oracle:    rho = -0.828571 with two-sided inclusive p = 42/720 = 0.058333.
    These are the numbers that resolve the matrix's -0.96/-0.97 discrepancy.
    """
    mod = _module()
    logk = [1, 2, 3, 4, 5, 6]
    raw = [0.546875, 0.601562, 0.429688, 0.390625, 0.255208, 0.179688]
    gauss = [0.617188, 0.591146, 0.570312, 0.520833, 0.505208, 0.546875]
    r = mod.spearman_exact(logk, raw)
    assert round(r["rho"], 6) == -0.942857
    assert r["two_sided"] == pytest.approx(12 / 720)
    g = mod.spearman_exact(logk, gauss)
    assert round(g["rho"], 6) == -0.828571
    assert g["two_sided"] == pytest.approx(42 / 720)


def test_incomplete_beta_reproduces_the_student_t_tail():
    """I_x(a,b) must be right, because the report uses it to identify p = 0.005.

    For rho = -0.942857 with n = 6, t = -5.6594 on df = 4, whose two-sided tail is
    0.004805. If this import-free implementation were wrong, the claim that the
    manuscript's 0.005 is the asymptotic approximation rather than a permutation p
    would rest on nothing.
    """
    mod = _module()
    t = 5.6594
    df = 4
    p = mod._betainc(df / 2.0, 0.5, df / (df + t * t))
    assert p == pytest.approx(0.004805, abs=2e-5)
    # boundaries
    assert mod._betainc(1.0, 1.0, 0.0) == 0.0
    assert mod._betainc(1.0, 1.0, 1.0) == 1.0
    # uniform case: I_x(1,1) = x
    assert mod._betainc(1.0, 1.0, 0.375) == pytest.approx(0.375, abs=1e-9)


def test_the_audit_registers_the_three_arithmetic_failures_it_reports():
    """Pinning the findings, not the prose.

    A clean pass is a valid result everywhere else, but here the audit's whole point is
    that it can fail. These three are the arithmetic defects in the claims matrix; if a
    future repair removes one, this test fails and the report must be revisited.
    """
    mod = _module()
    mod.FAILS.clear()
    mod.PROV_FAILS.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    joined = " ".join(mod.FAILS)
    assert len(mod.FAILS) == 3, mod.FAILS
    assert "strictly worse at ALL six widths" in joined
    assert "MATCHED-OCCUPANCY gap" in joined
    assert "upper bound on optimism" in joined
    # C5 must produce no arithmetic failure at all: it is the claim that survives.
    assert "C5" not in joined


def test_the_audit_is_deterministic():
    """Two runs must agree exactly; a drifting recomputation supports no verdict."""
    mod = _module()
    outs = []
    for _ in range(2):
        mod.FAILS.clear()
        mod.PROV_FAILS.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.main()
        outs.append(buf.getvalue())
    assert outs[0] == outs[1]


def test_the_audit_imports_no_project_analysis_module():
    """The assignment required the arithmetic to be independent of the project's modules.

    Checked against the parsed import graph, not the source text: the module docstring
    legitimately contains the words "import gd.*" while describing what it does not do,
    so a substring search would fail on prose (it did, and this test was wrong).
    """
    import ast

    tree = ast.parse(open(SCRIPT, encoding="utf-8").read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])
    for forbidden in ("gd", "stage_a", "topo_stats", "repair", "robust", "connectivity",
                      "scipy"):
        assert forbidden not in imported, (forbidden, sorted(imported))
    # the audit is allowed numpy/maths/json/os/sys/itertools only
    allowed = {"numpy", "json", "math", "os", "sys", "itertools", "__future__"}
    assert imported <= allowed, sorted(imported - allowed)
