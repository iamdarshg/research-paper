"""Fold the simpleFoam paragraph into `gd/sec_gates.py`, which owns Section 7.

`sec_gates.py` rewrites everything from its `HEAD` to `\\section{Discussion}`, and it runs LAST in
`build_paper.py`. So a paragraph inserted by a separate script is silently deleted on the next
build -- which is exactly what happened: the standalone inserter reported success and the PDF
came out byte-identical. The paragraph has to be emitted by the section's owner.

Idempotent: a second run replaces the block in place rather than appending it again.
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(HERE, "gd", "sec_gates.py")

LOADER_ANCHOR = '    bias = load("gate_g7_bias.json")\n'
LOADER_ADDED = '    bias = load("gate_g7_bias.json")\n    sf = load("gate_g7_simplefoam.json")\n'

ASSERT_ANCHOR = '    assert bias["ratio_model"]["slope_per_mach"] < 0\n'
ASSERT_ADDED = (
    '    assert bias["ratio_model"]["slope_per_mach"] < 0\n'
    '    # The simpleFoam arm is a separate, independent reason the gate is unevaluable: the\n'
    '    # reference is incompressible and the case fixes Re, so Mach is not in its problem.\n'
    '    # If a future case builder lets Mach change Re, this prose becomes false and the\n'
    '    # build must fail rather than keep narrating a mechanism that no longer holds.\n'
    '    _sfv = sf["viscosity_ladder"]\n'
    '    assert _sfv["reynolds_is_constant"] is True, _sfv\n'
    '    assert abs(_sfv["reynolds_min"] - 100000.0) < 1.0, _sfv["reynolds_min"]\n'
    '    _sfp = sf["power_of_two_test"]\n'
    '    assert _sfp["all_shared_groups_are_at_a_power_of_two_ratio"] is True, _sfp\n'
    '    assert _sfp["n_unshared_pairs_that_are_at_a_power_of_two_ratio"] == 0, _sfp\n'
    '    _sfg = sf["residual_groups"]\n'
    '    assert _sfg["16"]["n_rows"] == 10 and _sfg["24"]["n_rows"] == 4, _sfg\n'
    '    _sf_shared = sum(\n'
    '        len(g["machs"])\n'
    '        for d in _sfg.values()\n'
    '        for g in d["groups"]\n'
    '        if len(g["machs"]) > 1\n'
    '    )\n'
    '    assert _sf_shared == 11, _sf_shared\n'
    '    assert sf["n_rows"] == 14, sf["n_rows"]\n'
)

BLOCK_START = '    A("\\\\paragraph{The second reference arm cannot test Mach at all'
BLOCK_END = '    A("\\\\paragraph{Four numerical explanations were tested and refuted.}")\n'

BLOCK = r'''    _sfl = sf["viscosity_ladder"]
    _sf16 = sf["residual_groups"]["16"]
    _sfm = [
        g for d in sf["residual_groups"].values() for g in d["groups"] if len(g["machs"]) > 1
    ]
    _sfwide = max(_sfm, key=lambda g: len(g["machs"]))
    A("\\paragraph{The second reference arm cannot test Mach at all, and that is a different defect.}")
    A("The run book also quotes a \\texttt{simpleFoam} arm: %d rows, of which none lands"
      % sf["n_rows"])
    A("within $5\\%%$. That count has been read as further evidence against the internal")
    A("solver. It is not, and the reason is structural rather than numerical.")
    A("")
    A("\\texttt{simpleFoam} is incompressible. The case builder sets the dynamic viscosity")
    A("from $\\mu = \\rho U L / \\mathrm{Re}$, so $\\nu = U L / \\mathrm{Re}$ tracks the")
    A("freestream speed and the Reynolds number is reproduced exactly at every Mach number:")
    A("we measure $\\mathrm{Re} = %.1f$ to within $10^{-9}$ across $M = 0.05$ to $0.50$."
      % _sfl["reynolds_min"])
    A("For an incompressible solver with fixed geometry and fixed Re the normalised problem")
    A("is the same problem at every Mach---Mach is not a parameter of it. The measured drag")
    A("coefficient is therefore flat by construction, $C_d$ varying by only $%.1f\\%%$ across"
      % (100 * _sf16["cd_rel_spread"]))
    A("a tenfold Mach range, and that flatness is \\emph{correct} behaviour rather than a")
    A("defect in the reference.")
    A("")
    A("The residuals make the mechanism visible rather than merely plausible. All %d of the"
      % sum(len(g["machs"]) for g in _sfm))
    A("%d rows that share their normalised initial residuals with a row at a different"
      % sf["n_rows"])
    A("declared Mach sit in a group whose velocity ratio is an exact power of two: Mach")
    A("$%s$ agree in $C_d$ to $%s$."
      % ("/".join("%.2f" % m for m in _sfwide["machs"]), _sci(_sfwide["cd_rel_spread"])))
    A("Multiplying a binary float by two is exact, so those cases trace the identical")
    A("non-dimensional trajectory and their residuals coincide; every pair at a")
    A("non-power-of-two ratio differs in the fourth digit instead. We tested that prediction")
    A("rather than asserting it: %d shared groups all land on a power of two, and %d pairs"
      % (len(_sfm), sf["power_of_two_test"]["n_unshared_pairs_that_are_at_a_power_of_two_ratio"]))
    A("outside a shared group do.")
    A("")
    A("We first read the grouping as evidence that one case had been solved repeatedly, and")
    A("rebuilt the cases to check. They are not reused: between $M=0.05$ and $M=0.10$ the case")
    A("file sets differ in nine of fifteen files, including the freestream velocity in")
    A("\\texttt{0/U}, the patch name and the viscosity. The grouping is the fixed-Re")
    A("mechanism's signature, and the reuse reading is withdrawn.")
    A("")
    A("What this licenses is narrower than the pasted count suggests. \\textbf{It licenses")
    A("``these two columns disagree''. It does not license ``the internal solver is wrong''},")
    A("because the reference arm is structurally unable to respond to the variable under")
    A("test. A disagreement test needs a reference that varies with that variable; an")
    A("incompressible fixed-Re reference cannot test a compressibility-dependent solver, and")
    A("a $0$-of-$%d$ result from it is a statement about the comparison's design." % sf["n_rows"])
    A("")
    A("This is a second, independent reason the CFD gate is unevaluable, and it is not the")
    A("same as the first. The ladder above shows the \\texttt{sonicFoam} reference cannot")
    A("certify $5\\%%$ because it has not converged; this shows the \\texttt{simpleFoam}")
    A("reference cannot certify a Mach-dependent discrepancy because Mach is not in its")
    A("problem. Neither finding depends on the other, so the gate fails on both arms for two")
    A("different reasons.")
    A("")
'''

SCI_HELPER_ANCHOR = 'def esc(s):\n'
SCI_HELPER = '''def _sci(x: float, digits: int = 2) -> str:
    """Format a small number as a LaTeX power of ten."""
    if x == 0:
        return "0"
    e = 0
    v = abs(x)
    while v >= 10.0:
        v /= 10.0
        e += 1
    while v < 1.0:
        v *= 10.0
        e -= 1
    sign = "-" if x < 0 else ""
    return "%s%.*f\\\\times10^{%d}" % (sign, digits, v, e)


def esc(s):
'''


def once(src: str, old: str, new: str, label: str = "") -> str:
    n = src.count(old)
    assert n == 1, "%s: expected 1 occurrence, found %d" % (label or old[:40], n)
    return src.replace(old, new, 1)


def main() -> int:
    with open(TARGET, encoding="utf-8") as f:
        src = f.read()
    original = src

    if 'sf = load("gate_g7_simplefoam.json")' not in src:
        src = once(src, LOADER_ANCHOR, LOADER_ADDED, "loader")
    if "_sfv = sf[\"viscosity_ladder\"]" not in src:
        src = once(src, ASSERT_ANCHOR, ASSERT_ADDED, "asserts")
    if "def _sci(" not in src:
        src = once(src, SCI_HELPER_ANCHOR, SCI_HELPER, "sci helper")

    if BLOCK_START in src:
        start = src.index(BLOCK_START)
        # Replace up to and including the following "Four numerical explanations" line.
        marker = '\\paragraph{Four numerical explanations were tested and refuted.}'
        m = src.index(marker, start)
        line_start = src.rindex("\n", 0, m) + 1
        src = src[:start] + BLOCK + src[line_start:]
        action = "replaced"
    else:
        m = src.index('\\paragraph{Four numerical explanations were tested and refuted.}')
        line_start = src.rindex("\n", 0, m) + 1
        src = src[:line_start] + BLOCK + src[line_start:]
        action = "inserted"

    assert src.count(BLOCK_START) == 1, src.count(BLOCK_START)
    assert "def _sci(" in src
    assert 'sf = load("gate_g7_simplefoam.json")' in src

    with open(TARGET, "w", encoding="utf-8") as f:
        f.write(src)

    # Also retire the standalone inserter, which cannot work while sec_gates owns the range.
    stale = os.path.join(HERE, "gd", "sec_simplefoam.py")
    if os.path.exists(stale):
        os.remove(stale)

    print("%s simpleFoam block in sec_gates.py; bytes %d -> %d" % (action, len(original), len(src)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())