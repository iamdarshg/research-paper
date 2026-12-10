"""Compile and verify the manuscript and supplement.

Every earlier "verified in the PDF" check was vulnerable to text that compiles without
error but never reaches the page. An unescaped `%` alone silently deletes the rest of a
paragraph, which is how a whole result disappeared from the manuscript.

This routine makes the check reproducible:
  1. refuses to build if either source contains an unescaped `%`;
  2. compiles twice (cross-references);
  3. fails if LaTeX reports an error;
  4. fails if a required literal string is missing from the RENDERED text.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
def _find_pdflatex() -> Path:
    """Locate pdflatex without hard-coding this machine's TinyTeX install.

    The same defect the programme's older build had: a path that only exists on one
    host. CI runs on Linux, where TinyTeX lands under ~/.TinyTeX.
    """
    import shutil as _sh
    found = _sh.which('pdflatex')
    if found:
        return Path(found)
    for cand in (Path(r'C:\ProgramData\TinyTeX\bin\windows\pdflatex.exe'),
                 Path.home() / '.TinyTeX' / 'bin' / 'x86_64-linux' / 'pdflatex',
                 Path('/usr/bin/pdflatex')):
        if cand.exists():
            return cand
    return Path('pdflatex')


PDFLATEX = _find_pdflatex()

DOCS = {
    'manuscript-working': [
        'that is 80.0%', 'What this paper does put forward for that assessment', 'not searched for what it lacks', 'names the result which would falsify it', 'What would falsify these conclusions', 'a claim that only sounds measured', 'For a designer deciding whether to use it today', 'no fluid quantity from this pipeline should be read as aerodynamics', 'Every generator result in one place', 'What the generator produces', 'the panel is the first seventeen draws', 'A designer of a civilian multirotor wants to ask', 'answers with measurements rather than projections', 'unreproduced control rather than a verified one', 'What would change the answer', 'deficit localises to peak magnitude rather than topology', 'none is a parameter setting', 'That mean is itself a mixture', 'the aggregate describes neither mode', 'The misses are one-sided', 'tendency toward sparsity rather than scatter', 'convergence flag is false for this run', 'state after a fixed number of steps rather than a converged solution', 'On a separate twelve-shape sample', 'not the alignment-invariant overlap on twenty', 'generated geometry has since been passed to the fluid evaluator', 'the one fluid evaluation of generated geometry that was attempted', 'the single fluid evaluation of generated geometry is non-claim-bearing', 'with both of those properties qualified', 'so this is round-trip fidelity rather than independently verified', 'decodes near corpus-scale density', 'that is marginal rather than established', 'The pipeline works end to end, with one qualification', 'decodes to near-corpus density', 'so density remains marginal', 'just below the band', 'the twenty-seed forward pass does not replicate at n=40', 'appeared to pass while reporting 61.1', 'could look like a goalpost move', '8,681,669 parameters', '12 of 40 shapes pass in the first version', 'A generated sample at 0.24', '1.22% to 1.25%', '0.70, 0.64, 0.55, 0.82, 1.04', 'midpoint averages 2.03', 'span 0.24 to 3.7', 'the decoded midpoint is higher in every case', 'six arms reaches 15 of 16', '34 of 40 are connected', 'from 1.83', 'submission decision is negative', 'the exclusion list, so that no work is spent', 'not an artefact of sampling settings', '30 of 32 draws pooled over two disjoint seed blocks', '55 of 70 = 78.6', 'a negative control rather than a strong causal test', 'scaling by 1.5 raises median occupancy', '30.8 against 37.7', 'magnitude deficit at the peaks', 'far above the 27.5% at unit sampling temperature', 'containing the 77.5% reached by real latents', 'the generated population reaches 0.241', 'The self-test gives 0.395', 'scores 0.132 and 0.511 on the same aligned metric', '(11 of 40, 95% interval 14.6', '32 of 40 = 80.0% (95% interval 64.4',
        'label round-trip', 'locally convex', '96 of 96', '37 × 39 × 13', '0.016% to 0.877%', '41% of shapes', '80% of 20 draws', '17 of 20 at 0.7', 'not globally so', 'degrades gracefully on average',
        '168 times slower', 
        'free generation from a', 'three critical errors',
         'Density did not replicate at n=40 (median 0.71%', 'not equivalence', 'only differences near twenty-five',
        'scores 0.424 (median 0.412) over forty draws', 'scores 0.424 (median 0.412) over forty draws', '23 = 76.7% are single-component', 'exact 95% interval 57.7', 'average 0.352 against the 0.395 self-test',
        'near-copies', 'two modes', 'mode-aware reporting',
        'generated population’s favour (0.450 against 0.621', 'generated population’s favour (0.450 against 0.621', 'decoder therefore behaves convexly', 'unbounded logits', 'not a distance-to-manifold problem',  'somewhat flatter than real ones', 'the larger comparison qualifies that', 'of 2.09%, with a 10th percentile', 'excludes one real design in five', 'do not retroactively satisfy it', 'no longer prospective but executed', 'while density is marginal', 'it is not one', 'far below', 'non-claim-bearing by the solver', 'Pooling every block', 'an independent confirmation block (67.1', '30 of 32', 'repeats at 15 of 16', 'reported as suggestive, not established', 'intervals are wide (12–74%', 'against 3–56% at 1.0', 'understates performance on the separable', '0.432 for eleven', 'not linearly separable', 'no temperature at which samples', 'at 0.85 it falls to 0.318', 'reverses the ordering', 'not physical validation', 'geometry-dependent loads', 'misleading in either direction',
        'rises from 0.295 to 0.479', 'would be worse at higher guidance', 'reaches a mean of 0.273 over twenty shapes (median 0.211)', 'twenty further unused seeds (96500',
        'stated convention, not a derived threshold', 
    ],
    'supplement-working': [
        '4,840 epochs, 80.0 % label round-trip', '27.5 % connected (n=40)', 'the generated population reaches 0.241', 'The self-test gives 0.395', 'scores 0.132 and 0.511 on the same aligned metric', 'Twelve of the eighteen', 'earlier count is withdrawn',
        'Pooled evidence', '55/70', 'Density is marginal rather than pooled', 'not one, because density does not replicate', '30/32', '28/32', 'Steering, six-arm class 93.8 %', '(55/70) 67.1–87.5 %'
    ],
}


def overescaped_percent(src: str) -> list[int]:
    """Lines where a percent sign carries two or more backslashes (OVERESCAPE_V2).

    LaTeX prose needs exactly one. Two or more renders a visible backslash, which is
    how '\\\\%' reached the supplement once. Counting is done on the raw source so the
    check does not depend on shell quoting.
    """
    import re as _re
    bad = _re.compile('(?<![\\\\])' + '\\\\{2,}%')
    return [src.count('\n', 0, m.start()) + 1 for m in bad.finditer(src)]


def unescaped_percent(src: str) -> list[int]:
    return [src.count('\n', 0, m.start()) + 1 for m in re.finditer(r'(?<!\\)%', src)]


REQUIRED = {'manuscript-working': 126, 'supplement-working': 15}


def index_trace_values() -> list[str]:
    """The evidence index records raw stored values; check they still match."""
    import json as _json
    root = HERE
    arms = root / 'fastrun-arm'
    idx = (root.parent.parent / 'docs' / 'aegis' / 'work' /
           '2026-12-07-aircraft-paper' / 'evidence-index-v1.md')
    if not idx.exists():
        return []
    text = idx.read_text(encoding='utf-8')
    problems = []
    conf = sorted(arms.glob('confirmation-*.json'))
    if conf:
        d = _json.loads(conf[-1].read_text(encoding='utf-8'))
        for lit in (f"{d['fraction']:.4f}", f"{d['ci95'][0]:.4f}", f"{d['ci95'][1]:.4f}"):
            if lit not in text:
                problems.append(f'index missing confirmation value {lit}')
    craft = sorted(arms.glob('craft-confirmation-*.json'))
    if craft:
        d = _json.loads(craft[-1].read_text(encoding='utf-8'))
        for lit in (f"{d['mean']:.4f}", f"{d['selftest']:.4f}"):
            if lit not in text:
                problems.append(f'index missing craft value {lit}')
    return problems


def manifest_coverage() -> list[str]:
    """Fail if any script or result record on disk is absent from the manifest."""
    import json as _json
    here = HERE
    man = _json.loads((here / 'generator-manifest.json').read_text(encoding='utf-8'))
    missing = []
    for script in sorted(p.name for p in here.glob('*.py')):
        if script not in man['scripts']:
            missing.append(f'script {script}')
    tracked = set()
    for run in man['runs'].values():
        tracked |= {str(k) for k in run.get('files', {})}
    for rec in sorted(p.name for p in (here / 'fastrun-arm').glob('*.json')):
        if rec not in tracked:
            missing.append(f'record {rec}')
    return missing


def manifest_hash_mismatches() -> list[str]:
    """Every pinned hash must still match the file on disk.

    Run files are stored as {"bytes", "sha256"}; scripts as bare hash strings.
    Comparing the wrong shape reports dozens of false mismatches, so the shape is
    resolved explicitly here rather than inferred.
    """
    import hashlib as _hashlib
    import json as _json

    here = HERE
    man = _json.loads((here / 'generator-manifest.json').read_text(encoding='utf-8'))
    bad: list[str] = []

    def check(label, path, entry):
        if not path.exists():
            # Checkpoints and large binary caches are recorded by hash only and are
            # deliberately absent from a checkout (see .gitignore and .gitattributes).
            # Their absence in a clone is stated policy, not a failure; their presence
            # in a working tree is still hash-checked.
            if label.endswith(('.pt', '.pth', '.ckpt', '.npy', '.npz')):
                return
            bad.append(f'{label} missing')
            return
        expected = entry['sha256'] if isinstance(entry, dict) else entry
        # Hash the canonical (LF) form so a checkout and a working tree agree. Text
        # files written on Windows carry CRLF; git stores LF per .gitattributes, and
        # the previous byte-exact check therefore failed in every fresh clone.
        data = path.read_bytes()
        if path.suffix not in {'.pt', '.pth', '.ckpt', '.npy', '.npz', '.pdf'}:
            data = data.replace(b'\r\n', b'\n')
        actual = _hashlib.sha256(data).hexdigest()
        if actual != expected:
            bad.append(f'{label} hash mismatch (rebuild the manifest)')

    for name, ent in man['scripts'].items():
        check(name, here / name, ent)
    for run, d in man['runs'].items():
        for f, ent in d.get('files', {}).items():
            check(f'{run}/{f}', here / run / f, ent)
    return bad


def citations_resolve() -> list[str]:
    """Every \\cite key must have a \\bibitem and every \\bibitem must be cited.

    An orphaned reference or a dangling key is a defect pdflatex only warns about;
    this makes it a build failure. Numbers in the rendered text cannot be checked this
    way because \\cite{...} is resolved at typeset time.
    """
    import re as _re
    tex = HERE / 'manuscript-working.tex'
    if not tex.exists():
        return ['manuscript-working.tex missing']
    src = tex.read_text(encoding='utf-8')
    cut = src.find('\\begin{thebibliography}')
    if cut < 0:
        return ['manuscript has no bibliography']
    body, bib = src[:cut], src[cut:]
    cited = {k.strip() for m in _re.finditer(r'\\cite\{([^}]*)\}', body) for k in m.group(1).split(',')}
    keys = _re.findall(r'\\bibitem\{([^}]*)\}', bib)
    problems = []
    for k in keys:
        if k not in cited:
            problems.append(f'reference {k!r} listed but never cited')
    for k in sorted(cited):
        if k not in keys:
            problems.append(f'citation {k!r} has no bibliography entry')
    return problems


def abstract_states_each_result_once() -> list[str]:
    """A four-decimal result must not be asserted twice in the abstract.

    The abstract carried the 0.273 similarity result in two consecutive sentences,
    the second of which dropped the median and mixture caveats. Both sentences were
    individually pinned, so no needle caught it: duplication between guarded claims
    is invisible to per-claim checks.
    """
    import re as _re
    from collections import Counter as _Counter

    tex = HERE / 'manuscript-working.tex'
    if not tex.exists():
        return ['manuscript-working.tex missing']
    src = tex.read_text(encoding='utf-8')
    start = src.find('\\begin{abstract}')
    end = src.find('\\end{abstract}')
    if start < 0 or end < start:
        return ['abstract environment not found']
    abstract = src[start:end]
    counts = _Counter(_re.findall(r'\b\d\.\d{3,4}\b', abstract))
    return [f'abstract asserts {v} {k} times' for k, v in counts.items() if v > 1]


def headline_figures_carry_qualifiers() -> list[str]:
    """A headline figure must not be stated in a sentence that drops its qualifier.

    The craft mean 0.273 must sit with its median, mixture or sample size. This
    caught the title-block summary stating 0.273 alone while the abstract and body
    qualified it: a claim restated in a shorter form is where caveats disappear.
    """
    import re as _re

    tex = HERE / 'manuscript-working.tex'
    if not tex.exists():
        return ['manuscript-working.tex missing']
    src = tex.read_text(encoding='utf-8')
    # strip the bibliography: references are not claims
    cut = src.find('\\begin{thebibliography}')
    if cut > 0:
        src = src[:cut]

    required = {
        # an interval or an explicit below-reference statement also qualifies the claim;
        # what is forbidden is the bare figure with no median, mixture, sample size or interval
        '0.273': ('0.211', 'median', 'mixture', '0.189', 'interval'),
    }
    problems = []
    # split on sentence ends that are not escaped decimals
    for sent in _re.split(r'(?<=[.!?])\s+', src):
        for fig, quals in required.items():
            if fig in sent and not any(q in sent for q in quals):
                # report the fragment around the figure, not the sentence head: the
                # opening split can begin at the preamble and hide the actual claim
                at = sent.find(fig)
                frag = ' '.join(sent[max(0, at - 50):at + 50].split())
                problems.append(f'{fig} stated without {quals} near: ...{frag}...')
    return problems


def document_command_runs() -> list[str]:
    """The command the supplement tells a reader to run must actually run.

    The supplement printed a copy-paste command for evidence_audit.py. It failed with
    FileNotFoundError because four pinned copies were never materialised in the
    evidence snapshot. A reproducibility claim that fails on first use is worse than
    no claim, so it is executed here.
    """
    import subprocess as _sp
    import sys as _sys
    import tempfile as _tf

    script = HERE / 'evidence_audit.py'
    if not script.exists():
        return ['evidence_audit.py missing']
    with _tf.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'NEW_RUN'
        proc = _sp.run([_sys.executable, 'evidence_audit.py', '--output-dir', str(out)],
                       cwd=str(HERE), capture_output=True, text=True, timeout=1200)
        if proc.returncode != 0:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-1:]
            return [f'the documented evidence_audit command fails: {tail}']
        if not (out / 'analysis.json').exists():
            return ['the documented command ran but produced no analysis.json']
    return []


def claim_citations_are_pinned() -> list[str]:
    """Every record the claim table cites must be pinned by the manifest.

    The table named pilot_epoch3000_v2/accepted-gate.json, which does not exist, and
    two run directories were outside the manifest entirely. A citation to an unpinned
    or absent record is a claim whose evidence cannot be checked by the release.
    """
    import json as _json
    import re as _re

    man_path = HERE / 'generator-manifest.json'
    table = HERE.parent.parent / 'docs' / 'aegis' / 'work' / '2026-12-07-aircraft-paper' / 'claim-evidence-generator-v2.md'
    if not man_path.exists() or not table.exists():
        return ['manifest or claim table missing']
    man = _json.loads(man_path.read_text(encoding='utf-8'))
    pinned = {f for v in man['runs'].values() for f in v['files']}

    problems = []
    refs = set(_re.findall(r'`([\w\-/\.\*]+\.(?:json|npy|pt|md))`', table.read_text(encoding='utf-8')))
    for ref in sorted(refs):
        # a wildcard citation resolves if the pinned set holds any matching file
        stem = ref.split('/')[-1].split('*')[0].rstrip('-')
        name = stem or ref.split('/')[-1]
        if any(name in f for f in pinned):
            continue
        if (HERE / ref).exists():
            continue          # a protocol or document, not a run record
        problems.append(f'claim table cites {ref!r}, which is neither pinned nor present')
    return problems


def manuscript_has_a_figure() -> list[str]:
    """A generative-design paper for engineers must show what it generates.

    The manuscript had zero figures for sixteen pages: every claim about shape
    was numeric. This check requires at least one includegraphics whose file
    exists, so the portfolio cannot be lost in an edit.
    """
    import re as _re

    tex = HERE / 'manuscript-working.tex'
    if not tex.exists():
        return ['manuscript-working.tex missing']
    refs = _re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}', tex.read_text(encoding='utf-8'))
    if not refs:
        return ['manuscript contains no figure (no includegraphics)']
    return [f'figure {r!r} not found' for r in refs if not (HERE / r).exists()]


def floats_are_referenced() -> list[str]:
    """Every figure and table label must be referenced from the prose.

    An uncited float is skipped by readers and rejected by reviewers. Table 2 was
    added and then never mentioned; only its caption pointed at the figure.
    """
    import re as _re

    tex = HERE / 'manuscript-working.tex'
    if not tex.exists():
        return []
    src = tex.read_text(encoding='utf-8')
    labels = _re.findall(r'\\label\{(fig:[^}]*|tab:[^}]*)\}', src)
    problems = []
    for lab in labels:
        if f'\\ref{{{lab}}}' not in src:
            problems.append(f'{lab} is defined but never referenced from the text')
    return problems


def results_table_matches_records() -> list[str]:
    """The consolidated results table must agree with the claim audit.

    A summary table is the easiest place for a number to drift: it copies values
    that live in records. Each entry below is recomputed from fastrun-arm/ and
    must appear in the table's source.
    """
    import json as _json

    tex = HERE / 'manuscript-working.tex'
    arms = HERE / 'fastrun-arm'
    if not tex.exists() or not arms.exists():
        return []
    src = tex.read_text(encoding='utf-8')
    start = src.find('\\label{tab:results}')
    if start < 0:
        return ['results table (label tab:results) missing']
    table = src[start:src.find('\\end{tabular}', start)]

    problems = []
    audit = arms / 'claim-audit.json'
    if audit.exists():
        pooled = _json.loads(audit.read_text(encoding='utf-8')).get('pooled', {})
        for key, k, n in (('connectivity_T07', '55', '70'), ('steering_arms6', '30', '32'),
                          ('steering_arms4', '28', '32')):
            entry = pooled.get(key)
            if not entry:
                continue
            row = f"{entry['k']} & {entry['n']}"
            if row not in table:
                problems.append(f'table does not carry {row} for {key}')
    craft = sorted(arms.glob('craft-confirmation-*.json'))
    if craft:
        d = _json.loads(craft[-1].read_text(encoding='utf-8'))
        for lit in (f"{d['mean']:.3f}", f"{d['median']:.3f}", f"{d['selftest']:.4f}"):
            if lit not in table:
                problems.append(f'table does not carry craft value {lit}')
    return problems


def decision_docs_consistent() -> list[str]:
    """The go/no-go, claim table and index must carry the flags their records contain.

    These are hand-maintained prose, so they drift whenever a result changes and the
    prose is not revisited. Each entry is a (label, substring) pair derived from the
    records just read, so a changed record fails the build until the prose follows.
    """
    import json as _json

    docs = HERE.parent.parent / 'docs' / 'aegis' / 'work' / '2026-12-07-aircraft-paper'
    targets = {
        'submission-gonogo-v2.md': [
            'lbm_converged',            # the fluid run did not converge
            'has not had one',          # the evidence has no independent review
            'the one fluid evaluation attempted is non-claim-bearing',  # verdict sentence, site-specific
            'median 0.211',             # craft median against a mean of 0.273
            'mixture',                  # near-copies vs novel shapes
            'one-sided',                # density misses never fall above the band
            'marginal',                 # density verdict
            'round-trip',               # steering is label fidelity
        ],
        'claim-evidence-generator-v2.md': [
            'lbm_converged', '0.211', 'near-cop', 'one-sided', 'round-trip',
            'C12', 'C13',                      # the contribution and the falsification conditions
        ],
        'evidence-index-v1.md': [
            'lbm_converged', '0.211', 'one-sided', 'marginal',
        ],
        'constraints-compliance.md': [
            'No push', 'Do not write into the live dirty research tree', 'vacuously satisfied',
        ],
        'reviewer-ledger.md': [
            'lbm_converged', 'median 0.211', 'one-sided', 'near-copies',
        ],
    }

    problems: list[str] = []
    arms = HERE / 'fastrun-arm'

    # Sanity: the records backing these flags must actually say what the docs claim.
    cfd = sorted((arms / 'cfd-generated').glob('cfd-first-*.json'))
    if cfd:
        v = _json.loads(cfd[-1].read_text(encoding='utf-8'))['results'][0]['values']
        if v.get('lbm_converged') != 0.0:
            problems.append('cfd record now converges; the prose statements are stale')
    craft = sorted(arms.glob('craft-confirmation-*.json'))
    if craft:
        d = _json.loads(craft[-1].read_text(encoding='utf-8'))
        if f"{d['median']:.3f}" != '0.211':
            problems.append(f"craft median changed to {d['median']:.3f}; prose is stale")

    # The programme goal must still describe THIS paper. The approved handoff of
    # 2026-12-07 supersedes an earlier topology/identifiability pivot; when a pivot
    # happens the goal text and the release candidate drift apart silently.
    # Entry points must not present the superseded topology paper as the deliverable.
    for entry in (HERE.parent / 'README.md', HERE.parent / 'RELEASE_CANDIDATE.md'):
        if not entry.exists():
            continue
        etext = entry.read_text(encoding='utf-8')
        line = next((l for l in etext.splitlines() if 'paper of record' in l), '')
        if 'main.tex' in line and 'superseded' not in line and 'topology' not in line:
            problems.append(f'{entry.name} names manuscript/main.tex as the paper of record without noting it is superseded')

    # Every file path the README names must resolve, or a reader follows a dead pointer.
    import re as _re
    readme = HERE.parent / 'README.md'
    if readme.exists():
        rtext = readme.read_text(encoding='utf-8')
        for rel in sorted(set(_re.findall(r'`([\w./\-]+\.(?:tex|pdf|py|md|json))`', rtext))):
            # README paths may be relative to the programme root, gd/, the release
            # directory, or the repository root (docs/ lives there).
            if any((c / rel).exists() for c in (HERE.parent.parent, HERE.parent, HERE.parent / 'gd', HERE)):
                continue
            problems.append(f'README names {rel!r} which does not exist')

    # The README must state the submission status; a repository that only links a
    # go/no-go document leaves a reader to assume the paper is ready.
    if readme.exists():
        rtext2 = readme.read_text(encoding='utf-8')
        if 'Submission status: NO-GO' not in rtext2:
            problems.append('README does not state the current submission status (NO-GO)')

    goal = HERE.parent / 'GOAL.md'
    if goal.exists():
        gtext = goal.read_text(encoding='utf-8')
        for tok in ('aircraft', 'generative'):
            if tok not in gtext.lower():
                problems.append(f'GOAL.md no longer describes an aircraft generative-design paper ({tok!r} absent)')

    inv = HERE / 'SCRIPT-INVENTORY.md'
    if not inv.exists():
        problems.append('SCRIPT-INVENTORY.md missing (reproducibility boundary unstated)')
    else:
        itext = inv.read_text(encoding='utf-8')
        for tok in ('Runnable from a clone alone', 'Requires a checkpoint'):
            if tok not in itext:
                problems.append(f'SCRIPT-INVENTORY.md lacks {tok!r}')

    # Claims that a result never happened, contradicted by the records. These must not
    # appear in ANY of the documents - the mirror of the needle check.
    forbidden = {
        'no generated geometry has been passed': 'the fluid evaluation did happen',
        'no generated geometry has been submitted': 'the fluid evaluation did happen',
        'no generated geometry has been evaluated': 'the fluid evaluation did happen',
    }
    probes = [(docs / name, name) for name in list(targets)]
    probes += [(HERE / 'manuscript-working.tex', 'manuscript-working.tex'),
               (HERE / 'supplement-working.tex', 'supplement-working.tex')]
    for path, name in probes:
        if not path.exists():
            problems.append(f'{name} missing (forbidden-phrase check cannot run)')
            continue
        text = path.read_text(encoding='utf-8')
        for phrase, why in forbidden.items():
            if phrase in text:
                problems.append(f'{name} still asserts {phrase!r} - {why}')

    for name, needles in targets.items():
        path = docs / name
        if not path.exists():
            problems.append(f'{name} missing from the decision documents')
            continue
        text = path.read_text(encoding='utf-8')
        # case-insensitive: a status token written MARGINAL pins the same claim as marginal
        low = text.lower()
        missing = [n for n in needles if n.lower() not in low]
        if missing:
            problems.append(f'{name} lacks {missing}')

    return problems


def main() -> int:
    failures = []
    for gap in manifest_coverage():
        failures.append(f'manifest: {gap} not pinned')
    for gap in manifest_hash_mismatches():
        failures.append(f'manifest: {gap}')
    for gap in index_trace_values():
        failures.append(f'index: {gap}')
    for gap in headline_figures_carry_qualifiers():
        failures.append(f'qualifier: {gap}')
    for gap in abstract_states_each_result_once():
        failures.append(f'abstract: {gap}')
    for gap in floats_are_referenced():
        failures.append(f'floats: {gap}')
    for gap in results_table_matches_records():
        failures.append(f'results-table: {gap}')
    for gap in document_command_runs():
        failures.append(f'documented-command: {gap}')
    for gap in claim_citations_are_pinned():
        failures.append(f'citations-pinned: {gap}')
    for gap in manuscript_has_a_figure():
        failures.append(f'figures: {gap}')
    for gap in citations_resolve():
        failures.append(f'citations: {gap}')
    for gap in decision_docs_consistent():
        failures.append(f'decisions: {gap}')
    for name, n in REQUIRED.items():
        if len(DOCS[name]) < n:
            failures.append(f'{name}: only {len(DOCS[name])} needles, expected >= {n} (a needle edit silently failed)')
    # Percent checks run BEFORE the early return, so their failures are reported with
    # the others rather than silently dropped after `return 2`.
    checks_run = []
    for name in DOCS:
        tex = HERE / f'{name}.tex'
        psrc = tex.read_text(encoding='utf-8')
        bad = unescaped_percent(psrc)
        if bad:
            failures.append(f'{name}.tex: unescaped % on lines {bad}')
        over = overescaped_percent(psrc)
        if over:
            failures.append(f'{name}.tex: over-escaped % on lines {over}')
    checks_run.append(f'percent-escapes({"+".join(DOCS)})')
    if failures:
        print('REFUSING TO VERIFY:')
        for f in failures:
            print('  -', f)
        return 2
    if failures:
        print('REFUSING TO VERIFY:')
        for f in failures:
            print('  -', f)
        return 2

    for name, needles in DOCS.items():
        tex = HERE / f'{name}.tex'
        src = tex.read_text(encoding='utf-8')
        bad = unescaped_percent(src)
        if bad:
            failures.append(f'{name}.tex: unescaped % on lines {bad}')
            continue
        over = overescaped_percent(src)
        if over:
            failures.append(f'{name}.tex: over-escaped % on lines {over}')
            continue
        for _ in range(2):
            proc = subprocess.run([str(PDFLATEX), '-interaction=nonstopmode', '-file-line-error', tex.name],
                                  cwd=HERE, capture_output=True, text=True, errors='replace')
            if proc.returncode != 0 or re.search(r'^!', proc.stdout, re.M):
                errs = [l for l in proc.stdout.splitlines() if l.startswith('!') or re.match(r'^\./.*:\d+:', l)]
                failures.append(f'{name}: LaTeX failed: {errs[:3]}')
                break
        pdf = HERE / f'{name}.pdf'
        if not pdf.exists():
            failures.append(f'{name}: no PDF produced')
            continue
        doc = pymupdf.open(pdf)  # binary PDF reader; encoding is not a parameter
        # Page breaks inject the page number mid-line ("0.432 for 9 eleven"), so
        # needles are matched against text with stray page numbers stripped.
        raw = ' '.join(p.get_text() for p in doc)
        text = ' '.join(raw.split())
        text_nopage = __import__('re').sub(r'\s\b\d{1,3}\b\s+(?=[a-z])', ' ', text)
        missing = [n for n in needles if n not in text and n not in text_nopage]
        if missing:
            failures.append(f'{name}: rendered text missing {missing}')
        else:
            print(f'{name}: {doc.page_count} pages, all {len(needles)} required strings present')

    if failures:
        print('\nFAILURES:')
        for f in failures:
            print('  -', f)
        return 1
    # Name what ran, so a check that silently stopped being reached is visible in the
    # success output rather than only in the failures.
    ran = ['manifest-coverage', 'manifest-hashes', 'index-traces', 'qualifiers', 'abstract-once',
           'citations', 'decision-documents', 'needle-counts'] + checks_run
    print(f'checks run ({len(ran)}): ' + ', '.join(ran))
    print('ALL CHECKS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())