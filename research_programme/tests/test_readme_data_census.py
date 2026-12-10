"""Both data-census sentences in the README must agree with a fresh git census.

The README said "87 of the 112 files in data/ are tracked" in two places. By the time it was
read the measurement was 98 of 138. Nothing failed, because the existing count guard covers the
page/table/figure/tests numbers, and this sentence was not one of them -- a number nobody checks
is a number that is already wrong.
"""
import os
import subprocess
# Resolve git from PATH: the Windows installer path hard-coded here made every
# census test fail on any other host, including CI.
import shutil as _shutil
_GIT = _shutil.which("git") or r"D:\Git\cmd\git.exe"


HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)


def _census():
    """Only the tracked count is published: it is the same in the authoring tree and a clone.

    A sentence of the form "T of P present" cannot hold in both trees, and it did not: the README
    said 98 of 138 while the clone that ships it contains 98 files and no more.
    """
    r = subprocess.run([_GIT, "-C", PROG, "ls-files", "--", "data/"],
                       capture_output=True, text=True)
    trackable = [l for l in r.stdout.splitlines() if l.strip()]
    return len(trackable)


def test_both_data_census_sentences_match_a_fresh_count():
    import io
    import re
    tracked = _census()
    assert tracked > 0, "the census itself is broken: no tracked files under data/"
    rd = io.open(os.path.join(PROG, "README.md"), encoding="utf-8").read()

    # No sentence may state a "present on disk" denominator: it is false in one of the two trees.
    assert not re.search(r"\d+ of the \d+ files in `data/` are tracked", rd), (
        "the README states how many *present* files are tracked; that denominator differs "
        "between the authoring tree and a clone, so the sentence cannot be true in both")
    assert not re.search(r"\d+ of \d+ files tracked", rd), (
        "the README layout block states a present-file denominator")

    a = re.findall(r"(\d+) files under `data/` are tracked", rd)
    assert a, "the README no longer states the tracked data-file census"
    assert a == [str(tracked)], (
        "README says %r tracked files under data/; the tree has %d" % (a, tracked))

    b = re.findall(r"\((\d+) files tracked", rd)
    assert b, "the README layout block lost its data-file census"
    assert b == [str(tracked)], (
        "the layout block says %r; the tree has %d" % (b, tracked))


def test_the_sync_script_writes_the_same_census_the_test_measures():
    """The build owns the number, so the build's answer and the check's must agree."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "readme_counts", os.path.join(PROG, "gd", "sync_readme_counts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.data_file_census() == _census()
    assert mod.commits_ahead() == _commits_ahead()


def _commits_ahead():
    r = subprocess.run([_GIT, "-C", PROG, "rev-list", "--count",
                        "origin/main..HEAD"], capture_output=True, text=True)
    return int(r.stdout.strip())


def test_the_stated_distance_from_main_is_a_command_not_a_number():
    """A committed literal is stale by construction: writing it is a commit, which changes it.

    It was 121, then 128, then 129, wrong each time it was committed. The record must therefore
    state the command that measures it, and must not regress to a number.
    """
    import io
    import re
    rd = io.open(os.path.join(PROG, "README.md"), encoding="utf-8").read()
    m = re.search(r"is (\d+) commits ahead of", rd)
    assert not m, (
        "the README states the distance as the literal %s; committing that number changes it, "
        "so it cannot be correct" % m.group(1))
    assert "git rev-list --count origin/main..HEAD" in rd, (
        "the README does not tell a reader how to measure how far ahead of main it is")


def test_the_readme_pin_count_matches_the_verifier():
    """A count with three owners has two that drift.

    The manuscript footnote and `FINAL_ACCEPTANCE.md` are both generated from
    `len(build_checks())`; the README typed the number and said 134 while the verifier held 135.
    Nothing failed, because no guard covered it -- the same shape as the data-file census.
    """
    import io
    import re
    import sys
    sys.path.insert(0, PROG)
    from gd.verify_numbers import build_checks

    rd = io.open(os.path.join(PROG, "README.md"), encoding="utf-8").read()
    stated = re.findall(r"(\d+) pinned values", rd)
    assert stated, "the README no longer states how many values are pinned"
    assert stated == [str(len(build_checks()))], (
        "the README says %r pinned values; gd/verify_numbers.py builds %d"
        % (stated, len(build_checks())))


def test_the_sync_script_writes_the_pin_count_the_test_measures():
    """The build owns the number: its answer and the check's must agree."""
    import importlib.util
    import io
    import re
    import sys
    sys.path.insert(0, PROG)
    from gd.verify_numbers import build_checks

    spec = importlib.util.spec_from_file_location(
        "readme_counts_pins", os.path.join(PROG, "gd", "sync_readme_counts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rd = io.open(os.path.join(PROG, "README.md"), encoding="utf-8").read()
    rewritten = mod._sync_pin_count(rd)
    assert re.findall(r"(\d+) pinned values", rewritten) == [str(len(build_checks()))], (
        "the sync script does not write the verifier's own pin count")
