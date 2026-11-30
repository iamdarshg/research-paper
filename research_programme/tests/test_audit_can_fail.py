"""The deliverable audit must be able to fail, not merely to pass.

The audit originally checked only internal consistency: every number the package quotes
about itself had to agree with every other copy. That is necessary and it caught real
defects, but it cannot notice a deliverable that was never written, because nothing in
the package describes a file that is absent. Four such deliverables (the supplementary
material, dataset provenance, the limitations register and the resource report) were
missed by exactly this blind spot and were only found by hand.

These tests pin the fix: the deliverable table exists, every item in it resolves, and
pointing an item at a path that is not there produces a complaint naming that item.
"""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
AUDIT = os.path.join(PROG, "gd", "audit_deliverables.py")


def _module():
    spec = importlib.util.spec_from_file_location("audit_deliverables", AUDIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_mandate_deliverables_are_all_present():
    mod = _module()
    problems = []
    n = mod.deliverables(problems)
    assert n == len(mod.DELIVERABLES), (
        "only %d of %d deliverables resolve: %s"
        % (n, len(mod.DELIVERABLES), "; ".join(problems)))
    assert problems == []


def test_the_deliverable_table_covers_every_mandated_item():
    """22 distinct items in the mandate; the table must not silently shrink."""
    mod = _module()
    labels = [label for label, _ in mod.DELIVERABLES]
    assert len(labels) == 22, "the mandate lists 22 deliverables, the table has %d" % len(labels)
    assert len(set(labels)) == 22
    # two of the mandate's items are served by the same document; that is allowed, but every
    # other label must have its own entry
    joined = " ".join(labels).lower()
    for expect in ("supplementary", "provenance", "limitation", "resource",
                   "checkpoint", "reviewer", "reproduc", "bibliograph"):
        assert expect in joined, "no deliverable covers %r" % expect


def test_a_missing_deliverable_is_reported_by_name(monkeypatch):
    """Rename one entry to a path that cannot exist and demand a complaint naming it."""
    mod = _module()
    target_label = "limitations register"
    monkeypatched = []
    for label, paths in mod.DELIVERABLES:
        if label == target_label:
            monkeypatched.append((label, ["LIMITATIONS_that_does_not_exist.md"]))
        else:
            monkeypatched.append((label, paths))
    monkeypatch.setattr(mod, "DELIVERABLES", monkeypatched)

    problems = []
    n = mod.deliverables(problems)
    assert n == len(monkeypatched) - 1
    assert any("deliverables absent" in p for p in problems), problems
    assert any(target_label in p for p in problems), (
        "the complaint does not name the missing item: %s" % problems)


def test_an_empty_deliverable_counts_as_missing(monkeypatch, tmp_path):
    """A zero-byte file must not satisfy the audit: existence is not deliverability."""
    mod = _module()
    empty = tmp_path / "EMPTY.md"
    empty.write_bytes(b"")
    monkeypatched = [("limitations register", [str(empty)])]
    monkeypatch.setattr(mod, "DELIVERABLES", monkeypatched)

    problems = []
    n = mod.deliverables(problems)
    assert n == 0
    assert any("is empty" in p for p in problems), problems


def test_the_readme_names_the_command_that_rebuilds_the_paper():
    mod = _module()
    problems = []
    mod.deliverables(problems)
    assert problems == []
    readme = open(os.path.join(PROG, "README.md"), encoding="utf-8").read()
    assert "build_paper.py" in readme


def test_the_split_manifests_and_checkpoint_hashes_are_not_gitignored():
    """A fresh clone must be able to check what was held out.

    The definitive record of the held-out cohort is four .npy files totalling 37 KB.
    A blanket `research_programme/data/*.npy` rule, written to keep 316 MB of feature
    caches out of the tree, was swallowing them too, so the audit passed on the author's
    disk and failed on a clean checkout. This test asks git directly.
    """
    import subprocess

    repo = os.path.dirname(PROG)
    paths = [
        "research_programme/data/split_train.npy",
        "research_programme/data/split_val.npy",
        "research_programme/data/split_train_48.npy",
        "research_programme/data/split_val_48.npy",
    ]
    for rel in paths:
        out = subprocess.run(["git", "check-ignore", "-q", rel], cwd=repo,
                             capture_output=True, text=True)
        assert out.returncode == 1, (
            "%s is gitignored, so a clean checkout cannot verify the split" % rel)
    # the weights stay out on purpose; their hashes must be in
    out = subprocess.run(["git", "check-ignore", "-q",
                          "research_programme/data/checkpoint_manifest.json"],
                         cwd=repo, capture_output=True, text=True)
    assert out.returncode == 1, "the checkpoint hash manifest is gitignored"


def test_the_checkpoint_manifest_covers_every_shipped_checkpoint():
    import hashlib
    import json

    path = os.path.join(PROG, "data", "checkpoint_manifest.json")
    man = json.loads(open(path, encoding="utf-8").read())
    runs = os.path.join(PROG, "runs")
    if not os.path.isdir(runs):
        # The weights are 140 MB and deliberately not committed -- the manifest is the
        # deliverable. Verify what a weights-less checkout can verify, then skip the rest
        # rather than fail: this checkout simply has no checkpoints to compare against.
        assert man["n_checkpoints"] == len(man["entries"]) > 0
        for e in man["entries"]:
            assert len(e["sha256"]) == 64 and e["bytes"] > 0
        pytest.skip("runs/ is absent in this checkout; the manifest's hashes were verified "
                    "where the weights exist")
    on_disk = []
    for tag in sorted(os.listdir(runs)):
        d = os.path.join(runs, tag)
        if os.path.isdir(d):
            on_disk += [(tag, f) for f in sorted(os.listdir(d)) if f.endswith(".pt")]
    listed = [(e["run"], e["file"]) for e in man["entries"]]
    assert sorted(listed) == sorted(on_disk), (
        "manifest lists %d checkpoints, disk has %d" % (len(listed), len(on_disk)))
    # verify one hash end to end: a manifest nobody has checked is a guess
    e = man["entries"][0]
    p = os.path.join(runs, e["run"], e["file"])
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h == e["sha256"], "hash mismatch for %s/%s" % (e["run"], e["file"])
