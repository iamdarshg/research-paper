"""Check that the figure map's reasons are true, not merely plausible.

gd/figure_coverage.py records WHY each orphan is not in the manuscript. A reason is a claim,
and an unchecked claim is how a paper ends up asserting that Section 6.6 refutes something it
never mentions.

Four things this deliberately does NOT do, because each was a defect in an earlier version:

  (1) It does not test a reason with a substring of the document. The first version asked
      whether "6.6" appeared anywhere in the flattened PDF; it does, inside the number
      0.960693, so the check would have passed even if Section 6.6 did not exist.

  (2) It does not trust a table or figure NUMBER written in a reason. An earlier map cited
      "Table 5" for the capacity grid and "Table 4" for repair-by-arm; inserting one table
      earlier in the paper shifted them to 6 and 5, and the check still passed because it
      only asked whether some table with that number was referenced. Reasons now name a
      LaTeX label, and the printed number is resolved by matching the source caption against
      the captions the compiled PDF prints.

  (3) It does not judge a section citation by its TITLE. "The cluster statistics are in
      Section 6.2" is true even though 6.2 is titled "The failure is representational, not
      prior-induced" and never says "cluster" in the heading. Judging by title gave a false
      failure on a true claim; the test is whether the claimed subject appears in that
      section's BODY.

  (4) It does not only look at subsections. The first heading map read the 12pt subsection
      numbers and missed every top-level section, so a citation of "Section 2" failed with a
      heading list that started at 4.1. Top-level and subsection numbers are both parsed, and
      the numbering LaTeX assigns is rebuilt from the source and then checked against the
      PDF's own typography so the two cannot disagree.
"""
import io
import os
import re

import pymupdf

MS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "manuscript")
BS = chr(92)
RBS = BS * 2

STOP = {
    "the", "and", "that", "this", "with", "from", "into", "than", "then", "they", "them",
    "there", "their", "which", "while", "where", "when", "what", "would", "could", "should",
    "does", "for", "its", "was", "were", "are", "has", "have", "had", "been", "being",
    "became", "superseded", "retired", "reported", "paper", "claim", "claims", "analysis",
    "argument", "prose", "statistics", "statistic",
    # Citation scaffolding. Without these the "subject is in that section" test is satisfied
    # by any section at all: a probe that sent one reason to Section 2 "about xylography"
    # passed, because "section" and "about" are 5+ letters and appear in every section.
    "section", "sections", "about", "cites", "cited", "cited", "under", "above",
}


def _content_words(text):
    """5+ letter lowercase words that carry subject matter, minus the generic vocabulary."""
    return {w for w in re.findall(r"[a-z]{5,}", text.lower()) if w not in STOP}


def _informative_words(bodies):
    """Content words that are NOT near-universal across section bodies.

    A word present in most sections cannot evidence that a specific section covers a subject.
    The threshold is measured from the document rather than listed by hand, so a paper with
    different scaffolding vocabulary does not silently weaken the test.
    """
    n = max(1, len(bodies))
    df = {}
    for body in bodies:
        for w in _content_words(body):
            df[w] = df.get(w, 0) + 1
    return {w for w, c in df.items() if c / n < 0.5}


def _flat_and_doc():
    doc = pymupdf.open(os.path.join(MS, "main.pdf"))
    return doc, " ".join(" ".join(p.get_text().split()) for p in doc)


def _pdf_headings(doc):
    """Section number -> heading, from the PDF's heading typography.

    Subsection numbers are printed on their own line at 12pt. Top-level section numbers are
    printed at 14.3pt, also on their own line. Both are captured, because a citation may
    name either.
    """
    heads = {}
    for page in doc:
        d = page.get_text("dict")
        lines = []
        for b in d["blocks"]:
            for ln in b.get("lines", []):
                txt = "".join(s["text"] for s in ln["spans"]).strip()
                mx = max((s["size"] for s in ln["spans"]), default=0)
                lines.append((mx, txt))
        for i, (mx, txt) in enumerate(lines):
            is_num = re.fullmatch(r"[0-9]+(\.[0-9]+)?", txt) is not None
            if not is_num:
                continue
            if not (abs(mx - 12.0) < 0.1 or abs(mx - 14.3) < 0.2):
                continue
            for _m2, t2 in lines[i + 1:i + 3]:
                if t2:
                    heads[txt] = t2
                    break
    return heads


def _source_headings(tex):
    """(number, kind, title, start, end) in source order, numbered the way LaTeX numbers them.

    Sections get 1..N; subsections restart at 1 inside each section.

    `end` for a SUBSECTION is the start of the next heading. `end` for a SECTION is the start
    of the next top-level section, not of its own first subsection -- otherwise every word a
    section's subsections contain is invisible to a "is this subject in that section" test,
    and a reason that correctly cites Section 4 fails because the words live in 4.1-4.6.
    """
    pat = re.compile(RBS + r"(section|subsection)\*?\{([^}]*)\}")
    marks = [(m.start(), m.group(1), m.group(2)) for m in pat.finditer(tex)]
    out = []
    sec = 0
    sub = 0
    for i, (pos, kind, title) in enumerate(marks):
        if kind == "section":
            sec += 1
            sub = 0
            num = str(sec)
        else:
            sub += 1
            num = "%d.%d" % (sec, sub)
        if kind == "section":
            nxt = len(tex)
            for pos2, kind2, _t2 in marks[i + 1:]:
                if kind2 == "section":
                    nxt = pos2
                    break
        else:
            nxt = marks[i + 1][0] if i + 1 < len(marks) else len(tex)
        out.append((num, kind, title, pos, nxt))
    return out


def _pdf_captions(flat):
    out = []
    for m in re.finditer(r"(Table|Figure)\s+([0-9]+)\s*:", flat):
        out.append((m.group(1).lower(), int(m.group(2)), flat[m.end():m.end() + 400]))
    return out


def _source_captions(tex):
    out = {}
    for kind in ("table", "figure"):
        # Both the plain and the starred form. `figure*` is a different token, so a loop that
        # only looks for "\begin{figure}" reports the source as defining fewer figures than the
        # PDF prints, and the "printed once" check then fails on a document that is correct.
        for open_tok in (BS + "begin{" + kind + "}", BS + "begin{" + kind + "*}") :
            start = 0
            while True:
                a = tex.find(open_tok, start)
                if a < 0:
                    break
                close_tok = BS + "end{" + kind + "}"
                b = tex.find(close_tok, a)
                if b < 0:
                    break
                blk = tex[a:b]
                start = b + len(close_tok)
                lab = re.search(RBS + r"label\{((?:tab|fig):[^}]*)\}", blk)
                cap = re.search(RBS + r"caption\{((?:[^{}]|\{[^{}]*\})*)", blk)
                if lab and cap:
                    out[lab.group(1)] = (kind, cap.group(1))
    return out


def _resolve(label, caps, pdf_caps):
    """Match a source caption to the number the PDF printed in front of it.

    Scored by shared content words rather than an exact prefix, because LaTeX reflows maths:
    the source says '$k=16$, $n=96$' where the PDF prints 'k = 16, n = 96'.

    The bar is a FRACTION of the source caption's words, not a fixed count. A fixed count of 3
    was too lenient: renaming a caption's subject word still shared a dozen words with the
    stale printed caption, so a mismatch passed. Returns (kind, number, score, want_size).
    """
    if label not in caps:
        return None
    kind, caption = caps[label]
    want = _content_words(caption)
    best = None
    for pk, pn, pcap in pdf_caps:
        if pk != kind:
            continue
        score = len(want & _content_words(pcap))
        if best is None or score > best[2]:
            best = (pk, pn, score)
    if best is None or not want:
        return None
    if best[2] < 3 or best[2] / len(want) < 0.5:
        return None
    return (best[0], best[1], best[2], len(want))


def main(tex_path=None, pdf_path=None) -> int:
    """Check the figure map.

    `tex_path` and `pdf_path` exist so tests and probes can point at a COPY. An earlier probe
    rewrote `manuscript/main.tex` in place to inject a defect, which is unsafe on a tree more
    than one writer is editing: a build reading the file mid-probe would compile the injected
    source. Nothing here needs write access, so nothing here should take it.
    """
    tex_path = tex_path or os.path.join(MS, "main.tex")
    pdf_path = pdf_path or os.path.join(MS, "main.pdf")
    doc = pymupdf.open(pdf_path)
    flat = " ".join(" ".join(p.get_text().split()) for p in doc)
    tex = io.open(tex_path, encoding="utf-8").read()
    pdf_heads = _pdf_headings(doc)
    src_heads = _source_headings(tex)
    by_num = {num: (kind, title, a, b) for num, kind, title, a, b in src_heads}
    caps = _source_captions(tex)
    pdf_caps = _pdf_captions(flat)

    import figure_coverage as FC  # same directory

    checks = []

    def need(label, ok, detail=""):
        checks.append((label, bool(ok), detail))

    why = FC.WHY

    # --- the numbering LaTeX assigns (rebuilt from the source) must match the typography of
    # the compiled PDF, so a section citation cannot be checked against a number that means
    # something else in the artifact a reader actually opens.
    for num, kind, title, _a, _b in src_heads:
        printed = pdf_heads.get(num)
        if printed is None:
            continue
        same = _content_words(title) and (_content_words(title) & _content_words(printed))
        need("Section %s is %r in both source and PDF" % (num, title), bool(same),
             "source says %r, PDF prints %r" % (title, printed))

    # --- a cited label must exist, resolve to a printed float of the right kind, and that
    # printed float must be named in the document. A "superseded by" reason must name a
    # TABLE: citing a figure label means the results were superseded by another picture, which
    # is not what the map claims and is not something this check can otherwise detect.
    for fig, reason in sorted(why.items()):
        if reason.startswith("IN USE"):
            continue
        for lab in re.findall(r"((?:tab|fig):[A-Za-z0-9_]+)", reason):
            need("%s names an existing label %s" % (fig, lab), lab in caps,
                 "the reason cites a label the manuscript does not define")
            if lab not in caps:
                continue
            need("%s cites a table label, not %s" % (fig, lab), lab.startswith("tab:"),
                 "a superseded reason must point at the table that replaced the figure")
            got = _resolve(lab, caps, pdf_caps)
            need("%s resolves %s to a printed float" % (fig, lab), got is not None,
                 "no printed caption shares enough of %s's source caption" % lab)
            if got:
                pk, pn, score, nwant = got
                printed = "%s %d" % (pk.capitalize(), pn)
                need("%s cites %s, printed as %s" % (fig, lab, printed), printed in flat,
                     "%s's caption appears to be %s (matched %d of %d words)"
                     % (lab, printed, score, nwant))

    # --- a cited section must exist, and the subject the reason claims for it must appear in
    # that section's BODY (not its title, which need not name every topic it covers), using
    # words that are not near-universal across sections.
    #
    # Sections are cited by LABEL, not by printed number. The reason map used to say
    # "Section 6.6"; inserting two sections ahead of it renumbered everything and the check
    # kept passing because 6.6 still existed -- it just meant a different section. A label
    # cannot drift.
    bodies = {num: " ".join(re.sub(r"[^a-z ]", " ", tex[a:b].lower()).split())
              for num, _k, _t, a, b in src_heads}
    informative = _informative_words(bodies.values())

    def label_to_section(lab):
        """The section number that owns `\\label{lab}`, or None.

        The owning heading is the last one that starts before the label, which is true
        whether the label sits on the heading line or at the end of the opening paragraph.
        """
        pos = tex.find(BS + "label{" + lab + "}")
        if pos < 0:
            return None
        owner = None
        for num, _kind, _title, a, _b in src_heads:
            if a <= pos:
                owner = num
            else:
                break
        return owner

    for fig, reason in sorted(why.items()):
        for m in re.finditer(r"Section\s+([0-9]+(?:\.[0-9]+)?)", reason):
            sec = m.group(1)
            need("%s cites Section %s, which exists" % (fig, sec), sec in by_num,
                 "source defines sections %s" % ", ".join(sorted(by_num)))
            if sec not in by_num:
                continue
            _kind, title, _a, _b = by_num[sec]
            body = bodies[sec]
            want = _content_words(reason) & informative
            hit = sorted(w for w in want if w in body)
            need("%s: the subject it claims for Section %s is in that section" % (fig, sec),
                 len(hit) >= 2,
                 "Section %s (%r) contains none of %s" % (sec, title, sorted(want)))
        for lab in re.findall(r"sec:[A-Za-z0-9_:]+", reason):
            need("%s names an existing label %s" % (fig, lab),
                 (BS + "label{" + lab + "}") in tex,
                 "the reason cites a section label the manuscript does not define")
            sec = label_to_section(lab)
            need("%s resolves %s to a section" % (fig, lab), sec is not None,
                 "no heading precedes that label")
            if sec is None:
                continue
            body = bodies.get(sec, "")
            want = _content_words(reason) & informative
            hit = sorted(w for w in want if w in body)
            need("%s: the subject it claims for %s (Section %s) is in that section"
                 % (fig, lab, sec), len(hit) >= 2,
                 "Section %s (%r) contains none of %s"
                 % (sec, by_num[sec][1], sorted(want)))

    # --- the figures the map calls "IN USE" must be numbered, up to their own count.
    in_use = [k for k, v in why.items() if v.startswith("IN USE")]
    for n in range(1, len(in_use) + 1):
        need("Figure %d is referenced" % n, ("Figure %d" % n) in flat,
             "the map says %d figures are in use" % len(in_use))

    # --- numbering is contiguous on both axes, and every printed float is accounted for.
    printed_tabs = sorted({n for k, n, _c in pdf_caps if k == "table"})
    printed_figs = sorted({n for k, n, _c in pdf_caps if k == "figure"})
    need("table numbering has no gaps",
         printed_tabs == list(range(1, len(printed_tabs) + 1)), str(printed_tabs))
    need("figure numbering has no gaps",
         printed_figs == list(range(1, len(printed_figs) + 1)), str(printed_figs))
    n_src_tab = len([1 for k, _c in caps.values() if k == "table"])
    n_src_fig = len([1 for k, _c in caps.values() if k == "figure"])
    need("every table in the source is printed once", len(printed_tabs) == n_src_tab,
         "source defines %d tables, the PDF prints %d" % (n_src_tab, len(printed_tabs)))
    need("every figure in the source is printed once", len(printed_figs) == n_src_fig,
         "source defines %d figures, the PDF prints %d" % (n_src_fig, len(printed_figs)))

    bad = [c for c in checks if not c[1]]
    for label, ok, detail in checks:
        print("%s  %s%s" % ("ok  " if ok else "FAIL", label,
                            ("  (%s)" % detail) if detail and not ok else ""))
    if bad:
        print("\n%d claim(s) in the figure map are not borne out by the manuscript" % len(bad))
        return 1
    print("\nOK every reason in the figure map is borne out by the compiled manuscript "
          "(%d checks; %d tables, %d figures, %d sections)"
          % (len(checks), len(printed_tabs), len(printed_figs), len(by_num)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
