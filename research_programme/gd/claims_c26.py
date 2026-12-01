"""Declare C26 in the claims matrix: the oracle interval, and whose unit it is.

Final-review R9. The manuscript declared the (width, seed) configuration as its
independent unit, but width is a factor we set, not one we drew. Clustering on
it folds a designed main effect into the between-cluster variance and narrows
the interval. This claim records both intervals, the decomposition that explains
the difference, and the two ``plus or minus'' conventions the manuscript had
been printing without distinguishing.

Idempotent: replaces the section in place if it already exists.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")

HEAD = ("## C26 — The oracle interval is quoted under the clustering unit the "
        "design licenses, not the narrowest one")
ANCHOR = "# Claims deliberately NOT made"


def load(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def build():
    oc = load("oracle_clustered.json")
    cell, seed = oc["cell_clustered"], oc["seed_clustered"]
    dec = oc["decomposition"]
    two = oc["two_conventions"]
    ratio = oc["seed_half_width_over_cell_half_width"]

    assert cell["n"] == 18 and seed["n"] == 3
    assert seed["half_width"] > 1.5 * cell["half_width"], (
        "the seed-clustered interval is no longer materially wider than the "
        "cell-clustered one, so this claim has nothing to disclose")
    assert abs(two["sd_of_eighteen_cell_means"] - 0.0674) < 5e-4
    assert abs(two["pooled_sd_over_432_draws"] - 0.0772) < 5e-4, (
        "the two conventions have converged; if they are now the same "
        "quantity the paragraph distinguishing them must be rewritten")

    return "\n".join([
        HEAD,
        "",
        "**Statement.** The Gaussian oracle's single-component fraction is reported as",
        "`%.4f`, with a 95%% interval computed over **training seed** as the unit "
        "(%d seeds, six widths pooled per seed): `[%.4f, %.4f]`. The narrower "
        "cell-clustered interval `[%.4f, %.4f]` over the %d (width, seed) cells is "
        "also given, and is %.2f times narrower, because it treats width as a "
        "random factor when width is a factor we set."
        % (cell["mean"], seed["n"], seed["ci95"][0], seed["ci95"][1],
           cell["ci95"][0], cell["ci95"][1], cell["n"], ratio),
        "",
        "**Evidence.** `data/oracle_clustered.json`, produced by "
        "`gd/oracle_clustered.py` from `data/oracle_ci.json` (the 24-draw "
        "`A_posterior` means). The decomposition over the %d cell means gives "
        "width **%.1f%%** of the variance, seed **%.1f%%**, and interaction "
        "**%.1f%%**."
        % (cell["n"], 100 * dec["share_width"], 100 * dec["share_seed"],
           100 * dec["share_interaction"]),
        "",
        "**Regenerate.** `python gd/oracle_clustered.py` then "
        "`python gd/verify_numbers_strict.py`.",
        "",
        "**Displayed in.** Section 1 (\"It is not the prior\" bullet).",
        "",
        "**Seed scope.** All three training seeds, six widths, %d cells."
        % cell["n"],
        "",
        "### Why the cell-clustered interval is the wrong default",
        "",
        "The paper's own Section 4 declares the (width, seed) configuration the",
        "independent unit, so an interval over cells is internally consistent with",
        "that sentence. It is still not the interval a claim about a *generator*",
        "should carry: width was assigned by us, and the decomposition above shows",
        "it carries more variance than seed. Treating an assigned factor as random",
        "is the standard way a clustered interval comes out too narrow.",
        "",
        "### The two `±` conventions, which are not the same quantity",
        "",
        "| quantity | value | what it is |",
        "|---|---|---|",
        "| standard deviation of the %d cell means | %.4f | spread of the "
        "configuration means |" % (cell["n"], two["sd_of_eighteen_cell_means"]),
        "| pooled standard deviation, %d draws | %.4f | spread of individual "
        "draws |" % (432, two["pooled_sd_over_432_draws"]),
        "",
        "Both have been printed as \"`±`\" in different places. Every occurrence now",
        "says which it is. This is reviewer 3's N6, and it is a minor finding only",
        "because the two numbers are close; they are not interchangeable.",
        "",
        "**Correction recorded.** The draft wrote `$0.570 \\pm 0.067$` and described",
        "it as a between-configuration spread without saying that the configuration",
        "was the narrower of the two available units, and the abstract carried",
        "`$0.570 \\pm 0.067$` beside `$0.570 \\pm 0.077$` in the body with no",
        "statement that they are different quantities.",
        "",
        "**R9 reproduced.** This module's cell-clustered interval `[%.4f, %.4f]` and "
        "seed-clustered interval `[%.4f, %.4f]` match the reviewer's figures to four "
        "decimals, which is why the rest of the table is trusted."
        % (oc["r9_reproduced"]["cell_ci"][0], oc["r9_reproduced"]["cell_ci"][1],
           oc["r9_reproduced"]["seed_ci"][0], oc["r9_reproduced"]["seed_ci"][1]),
        "",
        "**Not claimed.** That the cell-clustered interval is wrong to report — it",
        "is the right interval for a claim about a *width*, and is kept beside the",
        "seed-clustered one for that reason. Nor that three seeds is enough for a",
        "precise variance estimate; three seeds give a `t` interval with two",
        "degrees of freedom, which is why it is wide.",
        "",
        "**Status.** verified.",
        "",
        "",
    ])


def main() -> int:
    src = open(MATRIX, encoding="utf-8").read()
    body = build()

    start = src.find(HEAD)
    if start >= 0:
        # Cut BEFORE the terminator, never one character into it. Both candidate
        # ends are indices of a first character that must survive: the "\n" that
        # opens the next "## C<n>" heading, and the "#" that opens the sentinel.
        # An earlier version added +1 to whichever came first, which decapitated
        # the sentinel and made the count go 1 -> 0 with no write.
        # The next "## " is not a safe terminator because the body contains
        # "### " subsections, so match a claim heading specifically.
        ends = [src.find(ANCHOR, start + 1)]
        nxt = re.search(r"\n## C\d+ ", src[start + 1:])
        if nxt:
            ends.append(start + 1 + nxt.start())
        ends = [e for e in ends if e > 0]
        assert ends, "C26 has no terminator"
        end = min(ends)
        assert src[end:end + 1] in ("#", "\n"), repr(src[end:end + 1])
        src = src[:start] + body.rstrip("\n") + "\n\n" + src[end:]
        print("replaced C26")
    else:
        at = src.find(ANCHOR)
        assert at > 0, "neither C26 nor the claims sentinel is present"
        src = src[:at] + body + src[at:]
        print("inserted C26")

    heads = [ln for ln in src.splitlines() if ln.startswith("## C")]
    assert len(heads) == len(set(heads)), "duplicate claim heading"
    assert src.count(ANCHOR) == 1, src.count(ANCHOR)
    open(MATRIX, "w", encoding="utf-8", newline="\n").write(src)
    print("claims:", len(heads), "bytes:", len(src))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())