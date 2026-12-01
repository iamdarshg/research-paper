"""The checkpoint verifier must be able to fail, not merely to pass.

Every guard in this package has at some point been written in a form that could
only ever print OK: a loop over an empty collection, a comparison whose two
sides came from the same field, a subset counted against a total when the subset
was empty. The checkpoint verifier is the newest such guard and it is the one
carrying finding R5, so it gets an adversarial test rather than a smoke test.

Each test drives the verifier against a deliberately damaged copy of the
manifest in a temporary directory. Nothing under `runs/` or `data/` is touched.
"""
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

import pytest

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



from gd import verify_checkpoints as C  # noqa: E402


def _manifest():
    with open(C.MANIFEST, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture()
def sandbox(tmp_path):
    """A manifest whose file paths point at a copy we may corrupt.

    Only ONE checkpoint and ONE split are copied, so a failing test runs in
    milliseconds. The verifier walks whatever entries the manifest names, so a
    one-row manifest exercises exactly the same code path as a sixty-row one.
    """
    man = _manifest()
    entry = man["entries"][0]
    name, meta = next(iter(man["splits"].items()))

    src = os.path.join(PROG, "runs", entry["run"], entry["file"])
    dst_dir = tmp_path / "runs" / entry["run"]
    dst_dir.mkdir(parents=True)
    shutil.copyfile(src, dst_dir / entry["file"])

    shutil.copyfile(os.path.join(PROG, "data", name), tmp_path / name)

    man["entries"] = [entry]
    man["splits"] = {name: meta}
    man["n_checkpoints"] = 1
    man["total_bytes"] = entry["bytes"]

    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(man), encoding="utf-8")
    return {"root": str(tmp_path / "runs"), "data": str(tmp_path),
            "manifest": str(path), "man": man, "entry": entry, "split": name}


def _run(sandbox):
    """Run the verifier against the sandbox by pointing its module constants at it."""
    old = (C.MANIFEST, C.RUNS, C.DATA)
    C.MANIFEST, C.RUNS, C.DATA = (sandbox["manifest"], sandbox["root"],
                                  sandbox["data"])
    try:
        return C.main(["--json"])
    finally:
        C.MANIFEST, C.RUNS, C.DATA = old


def test_the_undamaged_sandbox_passes(sandbox, capsys):
    """The control. Without this, a verifier that always failed would 'pass' the rest."""
    assert _run(sandbox) == 0, capsys.readouterr().out
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["checkpoints"]["n_found"] == 1
    assert out["splits"]["n_found"] == 1


def test_a_flipped_byte_fails_the_hash(sandbox, capsys):
    """Corruption, the defect a hash exists to catch."""
    p = os.path.join(sandbox["root"], sandbox["entry"]["run"],
                     sandbox["entry"]["file"])
    with open(p, "r+b") as f:
        f.seek(1024)
        b = f.read(1)
        f.seek(1024)
        f.write(bytes([b[0] ^ 0xFF]))
    assert _run(sandbox) == 1, "a flipped byte passed the verifier"
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["checkpoints"]["wrong_hash"], out["checkpoints"]


def test_an_absent_checkpoint_fails_rather_than_being_skipped(sandbox, capsys):
    """Absence read as agreement is the defect class this package corrected four times."""
    p = os.path.join(sandbox["root"], sandbox["entry"]["run"],
                     sandbox["entry"]["file"])
    os.remove(p)
    assert _run(sandbox) == 1, "a missing checkpoint passed the verifier"
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["checkpoints"]["missing"], out["checkpoints"]
    # The distinguishing assertion: n_found must fall. A verifier that iterated
    # only over files it found would report 1 of 1 present here.
    assert out["checkpoints"]["n_found"] == 0


def test_a_wrong_declared_total_fails_even_when_every_file_matches(sandbox, capsys):
    """The stale-manifest path: rows rewritten, totals left behind."""
    man = sandbox["man"]
    man["total_bytes"] = man["total_bytes"] + 1
    with open(sandbox["manifest"], "w", encoding="utf-8") as f:
        json.dump(man, f)
    assert _run(sandbox) == 1, "a manifest with wrong totals passed"
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["totals_ok"] is False
    assert not out["checkpoints"]["wrong_hash"], (
        "this arm must fail on the totals alone, so the files must still match")


def test_a_wrong_declared_count_fails(sandbox, capsys):
    man = sandbox["man"]
    man["n_checkpoints"] = 2
    with open(sandbox["manifest"], "w", encoding="utf-8") as f:
        json.dump(man, f)
    assert _run(sandbox) == 1
    assert json.loads(capsys.readouterr().out)["totals_ok"] is False


def test_a_split_that_does_not_match_fails(sandbox, capsys):
    """The splits are what makes the training/evaluation separation checkable,
    so a drifted split file must fail on its own rather than ride on the weights."""
    p = os.path.join(sandbox["data"], sandbox["split"])
    with open(p, "r+b") as f:
        f.seek(0)
        b = f.read(1)
        f.seek(0)
        f.write(bytes([b[0] ^ 0xFF]))
    assert _run(sandbox) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert out["splits"]["wrong_hash"], out["splits"]
    assert not out["checkpoints"]["wrong_hash"], (
        "the split arm must fail on the split, not on the weights")


def test_an_absent_manifest_is_an_error_not_an_empty_pass(sandbox, capsys):
    os.remove(sandbox["manifest"])
    assert _run(sandbox) == 2, "a missing manifest must not exit 0"


def test_the_shipped_manifest_matches_the_shipped_disk(capsys):
    """The real repository, not a sandbox. This is the claim in the README."""
    assert C.main([]) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert "60 of 60 files present" in out, out
    assert "4 of 4 files present" in out, out
