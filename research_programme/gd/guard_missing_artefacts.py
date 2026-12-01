"""Make the two untracked-artefact test modules skip honestly instead of failing.

A clean checkout of this repository fails fifteen tests, and every one of them
fails for the same reason: the artefacts they read are deliberately excluded from
git because they are 140 MB of model weights and a 76 MB feature cache, kept out
by .gitignore with a regenerating command recorded instead (R5). That is a
deliberate design, and `README.md` says so. But the tests did not know it: run from
a fresh clone they produced `checkpoints 0 of 60 files present` and
`FileNotFoundError: cache32.npy`, which look exactly like broken code.

A skip is the honest outcome. It names the artefact, it names the command that
produces it, and it is counted in pytest's skip total, so a reader can see the
difference between "not run here" and "passing". Inventing a synthetic checkpoint
to make the test green would be worse than the failure, because the test would then
be asserting something about a fixture rather than about the shipped artefact.

The two guards are applied here rather than by hand so the reason is written once
and both modules get the same treatment.
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GUARD_CKPT = '''import pytest

_PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NEEDS = os.path.join(_PROG, "runs", "res32_k16_s0", "vae.pt")


def _why_missing():
    """These tests read the shipped checkpoints, which .gitignore keeps out of git.

    README.md records the regeneration command and the size. A fresh clone therefore
    has the manifest but not the weights, and the honest outcome there is a skip, not
    a stack trace that reads like broken code.
    """
    if os.path.exists(_NEEDS):
        return None
    return ("shipped checkpoints are not in git (140 MB, see README.md); "
            "regenerate with gd/stage_a.py then gd/ship_manifests.py")


pytestmark = pytest.mark.skipif(_why_missing() is not None, reason=str(_why_missing()))

'''

GUARD_CACHE = '''import pytest

_PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NEEDS = os.path.join(_PROG, "data", "cache32.npy")


def _why_missing():
    """The 48-cubed feature cache is git-excluded at 76 MB; README.md has the command.

    Without it the producer cannot recompute the corpus reference row, so the
    artefact cannot be reproduced here. Skipping states that; passing would claim a
    reproduction that did not happen.
    """
    if os.path.exists(_NEEDS):
        return None
    return ("data/cache32.npy is not in git (76 MB, see README.md); "
            "regenerate with gd/prepare_corpus.py")


pytestmark = pytest.mark.skipif(_why_missing() is not None, reason=str(_why_missing()))

'''


def patch(rel, guard, anchor):
    path = os.path.join(HERE, rel)
    src = io.open(path, encoding="utf-8", newline="").read()
    NL = "\r\n" if "\r\n" in src else "\n"
    if "pytestmark = pytest.mark.skipif" in src:
        print("already guarded:", rel)
        return
    if src.count(anchor) != 1:
        sys.exit("%s: anchor %d times" % (rel, src.count(anchor)))
    src = src.replace(anchor, anchor + guard.replace("\n", NL), 1)
    io.open(path, "w", encoding="utf-8", newline="").write(src)
    compile(io.open(path, encoding="utf-8").read(), rel, "exec")
    print("guarded", rel)


patch("tests/test_checkpoint_manifest.py", GUARD_CKPT,
      "sys.path.insert(0, PROG)")
patch("tests/test_connectivity_all3_producer.py", GUARD_CACHE,
      "sys.path.insert(0, PROG)")