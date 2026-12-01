"""Red/green evidence for the C3/C4/C5 audit: does it notice a broken artefact?

Run standalone (`python gd/_redgreen_c3c4c5.py`). Not a pytest file: it is evidence that
the audit's checks are live, and it reports PASS/FAIL per mutation.

For each mutation we copy the real artefact into a temp dir, break exactly one thing, point
the audit's DATA global at that directory, and require that the audit complains. If a
mutation is NOT caught, the corresponding check is decorative and the verdict it supports
is worthless.
"""
import importlib.util
import io
import json
import os
import shutil
import contextlib
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
SCRIPT = os.path.join(HERE, "audit_c3c4c5.py")


def load_module():
    spec = importlib.util.spec_from_file_location("audit_c3c4c5_rg", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_with_data(tmpdir):
    mod = load_module()
    mod.DATA = tmpdir
    mod.FAILS.clear()
    mod.PROV_FAILS.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.audit_c3()
    return list(mod.FAILS), buf.getvalue()


def mutate(name, fn):
    tmp = tempfile.mkdtemp(prefix="rg_")
    try:
        for f in ("connectivity_all3.json", "connectivity.json", "connectivity_s12.json"):
            src = os.path.join(DATA, f)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(tmp, f))
        p = os.path.join(tmp, "connectivity_all3.json")
        d = json.load(open(p, encoding="utf-8"))
        fn(d)
        json.dump(d, open(p, "w", encoding="utf-8"))
        fails, out = run_with_data(tmp)
        return name, fails, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    print("=" * 78)
    print("RED/GREEN evidence — can the audit notice a broken artefact?")
    print("=" * 78)

    # baseline: the real artefact must produce only the known 'every width' failure
    fails0, _ = run_with_data(DATA)
    print(f"\nbaseline (real data): {len(fails0)} failure(s)")
    for f in fails0:
        print("   - " + f)
    assert len(fails0) == 1, "baseline should have exactly the one C3 ordering failure"
    print("  [OK] baseline is the single expected failure")

    cases = []

    def bump_all(d):
        for r in d["rows"]:
            for a in ("raw", "white", "gauss"):
                r["gen"][a]["frac_single_component"] += 0.01
    cases.append(("shift every frac_single by +0.01", bump_all,
                  "per-width means"))

    def break_sum(d):
        r = d["rows"][2]["gen"]["raw"]
        r["frac_ncomp_gt1"] = 0.5  # no longer sums to 1 with frac_single
    cases.append(("make frac_single + ncomp_gt1 + empty != 1", break_sum,
                  "== 1.0 in every all3 cell"))

    def flip_seed_agg(d):
        # make one all3 cell disagree with the mean of the per-seed files
        d["rows"][1]["gen"]["gauss"]["frac_single_component"] = 0.1234
    cases.append(("break all3 == 3-seed mean", flip_seed_agg,
                  "3-seed mean"))

    caught = 0
    for name, fn, expect in cases:
        mname, fails, out = mutate(name, fn)
        hit = [f for f in fails if expect in f]
        ok = bool(hit)
        caught += 1 if ok else 0
        print(f"\n  mutation: {mname}")
        print(f"    expected a failure mentioning {expect!r} -> "
              f"{'CAUGHT' if ok else 'MISSED'}")
        if ok:
            print(f"    [{hit[0][:100]}]")
        else:
            print(f"    failures seen: {fails}")

    print("\n" + "=" * 78)
    print(f"MUTATIONS CAUGHT: {caught}/{len(cases)}")
    if caught != len(cases):
        print("A missed mutation means that check is decorative.")
        return 1
    print("Every check is live: corrupting the artefact produces a complaint.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
