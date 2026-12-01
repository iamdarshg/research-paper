"""Apply the final reviewer's text corrections to manuscript/main.tex.

Every edit asserts EXACTLY ONE occurrence, so a stale anchor fails loudly instead of silently
missing or double-applying. Idempotent: a second run reports "already applied".
"""
import sys

TEX = "manuscript/main.tex"
src = open(TEX, encoding="utf-8").read()
applied, skipped, failed = [], [], []


def once(old, new, label):
    global src
    if new in src:
        skipped.append(label)
        return
    n = src.count(old)
    if n != 1:
        failed.append("%s (%d occurrences)" % (label, n))
        return
    src = src.replace(old, new, 1)
    applied.append(label)


# ------------------------------------------------------------------ R6: abstract width attribution
once(
    r"""emits single-component geometry only 34--90\% of the time, depending on latent width.""",
    r"""emits single-component geometry only $0.52$--$0.85$ of the time across the six latent
widths, and $0.34$--$0.90$ across all eighteen (width, training-seed) combinations: $57\%$ of
the variance is between seeds rather than between widths.""",
    "R6 abstract width attribution")

# ------------------------------------------------------------------ R7: abstract epoch curve
once(
    r"""better training lifts \emph{reconstruction} connectivity to $0.83$ without moving the oracle, and refining to $48^3$ lowers the oracle to $0.345$.""",
    r"""tripling the training budget moves reconstruction by at most $+0.21$ while moving the
oracle by $+0.004$, though the gain does not persist at a further tripling---so this is a
dissociation at matched budget, not a monotone reward for more training; refining to $48^3$
lowers the oracle to $0.345$.""",
    "R7 abstract epoch curve")

# ------------------------------------------------------------------ R14: repair range
once(
    r"""projection restores connectivity to $0.96$--$1.00$, but its cost is arm-dependent: median""",
    r"""projection restores arm-mean connectivity to $0.96$--$1.00$ (worst single cell $0.91$),
but its cost is arm-dependent: median""",
    "R14 repair range")

once(
    r"""repairs connectivity to $0.96$--$1.00$ yet retains only $71\%$""",
    r"""repairs arm-mean connectivity to $0.96$--$1.00$ (worst single cell $0.91$) yet retains
only $71\%$""",
    "R14 abstract repair range")

# ------------------------------------------------------------------ R15: abstract G1 framing
once(
    r"""\textbf{36.3\%} of held-out real aircraft (109 of 300).""",
    r"""\textbf{36.3\%} of held-out real aircraft (109 of 300), with two of its bounds
accounting for most of the rejections.""",
    "R15 abstract G1 framing")

# ------------------------------------------------------------------ R2: disclose the threshold
once(
    r"""aircraft and (ii) rejects the best generated arm by a useful margin. Scoring all""",
    r"""aircraft and (ii) rejects the best generated arm by a useful margin, which we set at a
discrimination of $0.25$ (calibrated corpus acceptance minus the best arm's). That is a
choice, and the admitted set is a monotone function of it: at $0.15$ and above exactly one
check is admitted, at $0.10$ two, at $0.05$ three. We report the curve rather than only its
value at our choice, and we note that $0.15$ to $0.40$ all give the same answer, so the result
is stable over a wide band of the threshold even though it is not threshold-free.
Scoring all""",
    "R2 threshold disclosure")

# ------------------------------------------------------------------ R12: concave-cell provenance
once(
    r"""with snapping disabled (732 cells at""",
    r"""with snapping disabled (732 cells, quoted from \texttt{checkMesh}'s own log line at
grid $32$ rather than from a measured field, because every grid returned exit code $0$ and is
known to be invalid only from the log) at""",
    "R12 concave-cell provenance")

# ------------------------------------------------------------------ R11: two oracle protocols
once(
    r"""0.358 single-component at $48^3$ against 0.559 at $32^3$, and over its full
re-draw distribution it reaches 0.345 $\pm$ 0.069 against 0.570 $\pm$
0.077.""",
    r"""0.358 single-component at $48^3$ against 0.559 at $32^3$ (one seeded draw per arm over
the six-width census), and over its full re-draw distribution it reaches 0.345 $\pm$ 0.069 at
$48^3$ against 0.570 $\pm$ 0.077 at $32^3$ ($24$ draws per configuration, so these are pooled
sds over draws, a different protocol from the single-draw census figure beside them).""",
    "R11 two oracle protocols")

# ------------------------------------------------------------------ R13: exact permutation p
once(
    r"""same column gives $\rho = -0.83$ with $p = 0.042$ and endpoints $0.617$ to $0.547$""",
    r"""same column gives $\rho = -0.83$ with \emph{exact} permutation $p = 0.033$ (asymptotic
$p = 0.042$; with $n = 6$ the exact two-sided floor is $2/720 = 0.0028$) and endpoints $0.617$
to $0.547$""",
    "R13 exact permutation p")

once(
    r"""($p = 0.042$), while raw and whitened both give $\rho = -0.94$ at $p = 0.005$, which do.""",
    r"""($p = 0.033$), while raw and whitened both give $\rho = -0.94$ at $p = 0.0028$, the
resolution floor of a six-point permutation test, which do.""",
    "R13 multiplicity second p")

# ------------------------------------------------------------------ R7: body epoch non-monotonicity
once(
    r"""three independent training seeds. More training lifts \emph{reconstruction} connectivity""",
    r"""three independent training seeds. More training lifts \emph{reconstruction} connectivity
at the shortest interval only: aggregated over the twelve cells the reconstruction mean is
$0.753$ at 25 epochs, $0.689$ at 75 and $0.677$ at 150, so the reward is not monotone and the
dissociation is best stated at matched budget rather than as a property of training length.
More training lifts \emph{reconstruction} connectivity""",
    "R7 body epoch non-monotonicity")

if __name__ == "__main__":
    for lbl in applied:
        print("  applied  %s" % lbl)
    for lbl in skipped:
        print("  skipped  %s (already applied)" % lbl)
    for lbl in failed:
        print("  FAILED   %s" % lbl)
    if failed:
        print("\nNOT WRITTEN: %d anchor(s) did not match exactly once" % len(failed))
        sys.exit(1)
    if applied:
        open(TEX, "w", encoding="utf-8", newline="\n").write(src)
        print("\nwrote %s (%d B)" % (TEX, len(src)))
    else:
        print("\nnothing to write")