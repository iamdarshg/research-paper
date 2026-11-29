"""Remove the stale pre-F1 blindness-scaling block (superseded by the algebraic-identity version)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(os.path.dirname(HERE), "manuscript", "main.tex")

OLD = "\\paragraph{The blindness scales as the volume argument predicts.}"
NEW = "\\paragraph{The blindness is an algebraic identity, and the algebra says it gets worse.}"

s = open(TEX, encoding="utf-8").read()
n_old, n_new = s.count(OLD), s.count(NEW)
print(f"before: old={n_old} new={n_new}")
if n_old and n_new:
    i, j = s.index(OLD), s.index(NEW)
    assert i < j, "old block is not before the new one"
    s = s[:i] + s[j:]
    if not s.rstrip().endswith("\\end{document}"):
        raise SystemExit("refusing to write: document no longer ends with \\end{document}")
    open(TEX, "w", encoding="utf-8", newline="").write(s)
    print("removed stale block")
print(f"after: old={s.count(OLD)} new={s.count(NEW)} "
      f"labels={s.count(chr(92) + 'label{tab:blind_res}')}")