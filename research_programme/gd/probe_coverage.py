"""Prove coverage_claim_checks can fail on each of its figures, and on absence.

The first version hard-coded the figures it mutated (124, 603, 94, 15.6, 376, 25.0). When
gd/sec_repro.py started regenerating the paragraph, those literals moved and six of seven probes
reported "anchor appears 0 times" -- a probe that cannot fire, silently. That is the same
typed-number defect the paragraph itself was fixed for, one level down, so the probes now read
the current values out of the live text and mutate whatever is actually there.
"""
import os
import re
import sys

sys.path.insert(0, ".")
from gd import verify_numbers as V

raw = V.read_tex_tree()
body = "\n".join("" if ln.lstrip().startswith("%") else V.strip_comment(ln)
                 for ln in raw.splitlines())
base = re.sub(r"\s+", " ", body.replace("$", ""))

clean = V.coverage_claim_checks(base)
print("clean complaints:", len(clean))
for c in clean:
    print("   ", c)


def grab(pattern, label):
    m = re.search(pattern, base)
    if not m:
        raise SystemExit("cannot read %s out of the paragraph; the probe would test nothing: %r"
                         % (label, pattern))
    return m.group(0), m.group(1)


pins_txt, pins = grab(r"rereads (\d+) reported values", "pin count")
den_txt, den = grab(r"contains (\d+) distinct decimal tokens", "all-text denominator")
cov_txt, cov = grab(r"pin set covers (\d+)", "covered count")
allpct_txt, allpct = grab(r"pin set covers \d+ \((\d+\.\d+)", "all-text percentage")
pro_txt, pro = grab(r"(\d+) of \d+ \(", "prose covered count")
proden_txt, proden = grab(r"\d+ of (\d+) \(", "prose denominator")
propct_txt, propct = grab(r"\d+ of \d+ \((\d+\.\d+)", "prose percentage")

print("live figures: pins=%s all=%s/%s (%s%%) prose=%s/%s (%s%%)"
      % (pins, cov, den, allpct, pro, proden, propct))


def bump(old, digits, label, delta=3.0, integer=True):
    """Return a (label, old, new) triple with `old` replaced by a perturbed copy."""
    if integer:
        new_digits = str(int(digits) + int(delta))
    else:
        new_digits = "%.1f" % (float(digits) + delta)
    return (label, old, old.replace(digits, new_digits, 1))


MUT = [
    bump("rereads %s reported values" % pins, pins, "pin count %s -> %s" % (pins, int(pins) + 3)),
    bump("contains %s distinct decimal tokens" % den, den,
         "denominator %s -> %s" % (den, int(den) + 3)),
    bump("pin set covers %s" % cov, cov, "covered %s -> %s" % (cov, int(cov) + 3)),
    ("all-text pct %s -> %s" % (allpct, "%.1f" % (float(allpct) + 9.0)),
     "pin set covers %s (%s" % (cov, allpct),
     "pin set covers %s (%.1f" % (cov, float(allpct) + 9.0)),
    ("prose denominator %s -> %s" % (proden, int(proden) + 4),
     "%s of %s" % (pro, proden), "%s of %d" % (pro, int(proden) + 4)),
    ("prose pct %s -> %s" % (propct, "%.1f" % (float(propct) + 5.0)),
     "%s of %s (%s" % (pro, proden, propct),
     "%s of %s (%.1f" % (pro, proden, float(propct) + 5.0)),
    ("paragraph deleted", "rereads ", "REWRITTEN "),
]

caught = 0
for label, old, new in MUT:
    n = base.count(old)
    if n != 1:
        print("  SKIP   %-34s anchor appears %d times" % (label, n))
        continue
    out = V.coverage_claim_checks(base.replace(old, new, 1))
    if out:
        caught += 1
        print("  CAUGHT %-33s %s" % (label, out[0][:66]))
    else:
        print("  MISSED %-33s (pin cannot see this drift)" % label)

print("\ncaught %d/%d" % (caught, len(MUT)))
print("tree untouched:", V.read_tex_tree() == raw)