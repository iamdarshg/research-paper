"""Rewrite the constructive-witness paragraph so it carries the proposition's strong form.

Reviewer finding F18 (REVIEWER_FINDINGS_2.md) observed that the two-blob witness is weaker than
the proposition it illustrates: the proof says every confusion-matrix metric depends only on the
multiset of (prediction, ground-truth) labels, hence is invariant under ANY re-arrangement of the
same voxels, while the witness only swaps two single voxels.  The reviewer demonstrated the
strong form by hand (relocating a 644-voxel shape to random positions left every metric
bit-identical while the component count went 1 -> 509) and also showed that our control row
printed the same accuracy as the main rows, so it proved nothing about accuracy tracking counts.

Both criticisms were correct.  `gd/arrangement_witness.py::permutation_witness` now builds the
strong form at full scale and an honest control, and this module rewrites the paragraph so the
document reports what was measured rather than the weaker claim.

Idempotent: the paragraph is located by its marker heading and replaced wholesale.
"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
MAIN = os.path.join(HERE, "manuscript", "main.tex")

MARKER = "\\paragraph{A constructive witness, in the form the proof requires.}"
STALE = [
    "\\paragraph{A constructive witness.}",
    MARKER,
]
END_ANCHOR = "\\subsection{Leakage-free splitting}"


def tex_escape(s):
    return s.replace("_", chr(92) + "_")


def build():
    with open(os.path.join(DATA, "arrangement_witness.json"), encoding="utf-8") as f:
        w = json.load(f)
    p = w["permutation"]          # the strong-form record
    perm = p                       # flat: no nested "permutation" key
    bridged = w["rows"][0]
    decorated = w["rows"][1]
    ctl = w["control"]

    bm = bridged["metrics"]
    dm = decorated["metrics"]

    lines = [
        MARKER,
        "The proof is abstract, so we exhibit two witnesses at different strengths.",
        "",
        "\\emph{The exchange witness.} Take a ground truth of two solid blocks separated by exactly",
        "one empty voxel-wide slice. Filling the single gap voxel yields a volume with one",
        "component; filling a different single voxel on the face of one block yields a volume with",
        "two. Both add exactly one false positive and neither removes a true positive, so the",
        "confusion matrix is identical and accuracy, IoU, Dice, precision, recall and $F_1$ agree",
        f"to twelve decimal places (${bm['accuracy']:.6f}$, ${bm['iou']:.6f}$, ${bm['dice']:.6f}$",
        f"on a $32^3$ grid), while the component count goes from ${bridged['ncomp']}$ to",
        f"${decorated['ncomp']}$.",
        "",
        "\\emph{The permutation witness, at the scale of a real shape.} The exchange above moves",
        "two voxels, which a reader may suspect of being a degenerate case. The proposition's",
        "strong form is that the metrics depend only on the multiset of labels, so any",
        "re-arrangement with the same counts must score identically. We therefore take one",
        f"held-out aircraft of ${{{perm['voxels']}}}$ voxels and construct two predictions of exactly",
        f"${perm['voxels']}$ voxels, both disjoint from it: a uniformly scattered cloud, and a single",
        f"contiguous slab. Both have $\\mathrm{{TP}}=0$, $\\mathrm{{FP}}={{{perm['voxels']}}}$,",
        f"$\\mathrm{{FN}}={{{perm['voxels']}}}$, so every metric agrees to the last bit",
        f"(accuracy ${perm['accuracy']:.6f}$, IoU ${perm['iou']:.6f}$, Dice ${perm['dice']:.6f}$),",
        f"while the component count is ${perm['ncomp_scattered']}$ for the cloud and",
        f"${perm['ncomp_slab']}$ for the slab. One of these is an aircraft-shaped void filled with",
        "dust and the other is a solid block; no reweighting of these counts can tell them apart,",
        "because the counts are equal as integers.",
        "",
        "\\emph{The control, and a correction.} A witness of equality is worthless if the",
        "instrument cannot register inequality either, so we include a control volume whose counts",
        f"\\emph{{do}} differ. Our first control removed one true positive --- which changes the counts",
        "but leaves $(\\mathrm{TP}+\\mathrm{TN})/N$ untouched, so the control row printed exactly the",
        "same accuracy as the witness rows and demonstrated nothing. The control now adds five",
        f"false positives, and its accuracy (${ctl['metrics']['accuracy']:.6f}$) is measurably",
        "different from the witness rows, so accuracy does track the counts in general and the",
        "witness is not an artefact of a blind instrument.",
        "",
        "Both witnesses and the control are generated and checked by",
        f"\\texttt{{{tex_escape('gd/arrangement_witness.py')}}} into",
        f"\\texttt{{{tex_escape('data/arrangement_witness.json')}}}; the script exits non-zero if any",
        "of the five checks fails, including the control check.",
        "",
    ]
    return "\n".join(lines)


def main():
    with open(MAIN, encoding="utf-8") as f:
        src = f.read()
    assert "\\end{document}" in src, "main.tex is truncated"

    new = build()

    # Find the existing paragraph: from whichever marker is present up to the next subsection.
    start = -1
    used = None
    for cand in STALE:
        i = src.find(cand)
        if i >= 0:
            start, used = i, cand
            break
    if start < 0:
        raise SystemExit("no witness marker found; refusing to guess")

    end = src.find(END_ANCHOR, start)
    if end < 0:
        raise SystemExit(f"end anchor {END_ANCHOR!r} not found after the witness marker")

    old = src[start:end]
    src = src[:start] + new + "\n" + src[end:]

    with open(MAIN, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)

    remaining = sum(src.count(c) for c in STALE[:-1])
    print(f"replaced witness paragraph (matched {used!r}); retired markers now {remaining}; "
          f"markers now {src.count(MARKER)}; len {len(src)}")


if __name__ == "__main__":
    main()