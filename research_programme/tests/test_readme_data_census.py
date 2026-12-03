"""Both data-census sentences in the README must agree with a fresh git census.

The README said "87 of the 112 files in data/ are tracked" in two places. By the time it was
read the measurement was 98 of 138. Nothing failed, because the existing count guard covers the
page/table/figure/tests numbers, and this sentence was not one of them -- a number nobody checks
is a number that is already wrong.
"""
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)


def _census():
    total = len([f for f in os.listdir(os.path.join(PROG, "data"))
                 if os.path.isfile(os.path.join(PROG, "data", f))])
    r = subprocess.run([r"D:\Git\cmd\git.exe", "-C", PROG, "ls-files", "--", "data/"],
                       capture_output=True, text=True)
    trackable = [l for l in r.stdout.splitlines() if l.strip()]
    return len(trackable), total


def test_both_data_census_sentences_match_a_fresh_count():
    import io
    import re
    tracked, total = _census()
    assert tracked > 0 and total > 0 and tracked <= total, (
        "the census itself is broken: %d of %d" % (tracked, total))
    rd = io.open(os.path.join(PROG, "README.md"), encoding="utf-8").read()

    a = re.findall(r"(\d+) of the (\d+) files in `data/` are tracked", rd)
    assert a, "the README no longer states the data-file census"
    assert a == [(str(tracked), str(total))], (
        "README says %r tracked of present; the tree has %d of %d"
        % (a[0], tracked, total))

    b = re.findall(r"(\d+) of (\d+) files tracked", rd)
    assert b, "the README layout block lost its data-file census"
    assert b == [(str(tracked), str(total))], (
        "the layout block says %r; the tree has %d of %d" % (b[0], tracked, total))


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
    r = subprocess.run([r"D:\Git\cmd\git.exe", "-C", PROG, "rev-list", "--count",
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