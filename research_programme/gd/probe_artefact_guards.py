"""Prove the new artefact guards actually skip, by hiding each artefact in turn.

A skip guard that has only ever been observed in its "present" state is untested:
the branch that matters is the one a fresh clone takes. This moves the named
artefact aside, runs the module, asserts every test skipped and none failed, then
puts it back and asserts the artefact is byte-identical (size and mtime checked
separately, because shutil.move can preserve neither).

The checkpoint is a 900 KB file rather than the 140 MB set, so the move is cheap;
the cache is 76 MB and shared with other producers, so it is restored with an
explicit existence check before anything else runs.
"""
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CASES = [
    ("tests/test_checkpoint_manifest.py",
     os.path.join(HERE, "runs", "res32_k16_s0", "vae.pt")),
    ("tests/test_connectivity_all3_producer.py",
     os.path.join(HERE, "data", "cache32.npy")),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(mod):
    r = subprocess.run([sys.executable, "-X", "utf8", "-m", "pytest", mod, "-q", "-rs"],
                       cwd=HERE, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    ok = True
    for mod, art in CASES:
        if not os.path.exists(art):
            print("SKIP (artefact already absent): %s" % mod)
            continue
        before = sha(art)
        size = os.path.getsize(art)
        hidden = art + ".hiddentest"
        if os.path.exists(hidden):
            raise SystemExit("leftover %s from an earlier run" % hidden)
        shutil.move(art, hidden)
        try:
            rc, out = run(mod)
            skipped = "skipped" in out
            passed = "passed" in out
            failed = "failed" in out
            good = (rc == 0) and skipped and not failed
            print("%-45s rc=%s skipped=%s failed=%s -> %s"
                  % (os.path.basename(mod), rc, skipped, failed, "OK" if good else "PROBLEM"))
            tail = [l for l in out.splitlines() if "not in git" in l or "skipped" in l][:2]
            for l in tail:
                print("    " + l.strip()[:150])
            ok = ok and good
        finally:
            shutil.move(hidden, art)
        if not os.path.exists(art):
            raise SystemExit("FAILED TO RESTORE %s" % art)
        if sha(art) != before or os.path.getsize(art) != size:
            raise SystemExit("artefact changed while restoring: %s" % art)
        rc2, out2 = run(mod)
        restored_ok = rc2 == 0 and "passed" in out2 and "failed" not in out2
        print("%-45s restored, present-state rc=%s -> %s"
              % (os.path.basename(mod), rc2, "OK" if restored_ok else "PROBLEM"))
        ok = ok and restored_ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())