"""Validation of the geometry descriptor suite against analytically constructed
rotorcraft with known arm counts and known radial structure.

This is the calibration gate for the instrument used throughout the paper: if the
descriptor suite cannot recover the arm count of a synthetic k-rotor, its corpus
statistics cannot be trusted.
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gd.descriptors import describe, DESC_NAMES  # noqa: E402

S = 96
C = S / 2.0


def make_rotorcraft(k, arm_len=30.0, arm_w=3.0, hub_r=6.0, rotor_r=7.0, z=4.0):
    """Synthetic multirotor: solid hub, k radial arms, k rotor discs at the tips."""
    g = np.zeros((S, S, S), dtype=np.uint8)
    yy, xx = np.indices((S, S))
    # hub
    g[..., :] = 0
    hub = ((yy - C) ** 2 + (xx - C) ** 2) <= hub_r ** 2
    g[hub, 2:2 + int(z)] = 1
    for i in range(k):
        th = 2 * np.pi * i / k
        # arm: a rotated rectangle from hub to arm_len
        dy, dx = np.sin(th), np.cos(th)
        t = (yy - C) * dy + (xx - C) * dx        # along-arm coordinate
        s = -(yy - C) * dx + (xx - C) * dy       # across-arm coordinate
        arm = (t >= 0) & (t <= arm_len) & (np.abs(s) <= arm_w)
        g[arm, 2:2 + int(z)] = 1
        # rotor disc at the tip
        cy, cx = C + arm_len * dy, C + arm_len * dx
        disc = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rotor_r ** 2
        g[disc, 2:2 + int(z)] = 1
    return g.astype(np.float32)


def test_empty_is_all_zero():
    d = describe(np.zeros((S, S, S), np.float32))
    assert all(d[k] == 0.0 for k in DESC_NAMES), d


def test_single_cube_counts():
    v = np.zeros((S, S, S), np.float32)
    v[10:20, 10:20, 10:15] = 1.0
    d = describe(v)
    assert d["n_vox"] == 10 * 10 * 5
    assert d["ext_x"] == 10 and d["ext_y"] == 10 and d["ext_z"] == 5
    assert d["n_comp3d"] == 1 and d["n_comp_top"] == 1
    assert abs(d["aspect_xy"] - 1.0) < 1e-9


def test_arm_count_recovered():
    """The k-th rotational harmonic must recover k for k in {3,4,5,6,8}."""
    ok, bad = [], []
    for k in (3, 4, 5, 6, 8):
        d = describe(make_rotorcraft(k))
        (ok if int(d["n_arms"]) == k else bad).append((k, d["n_arms"], d["sym_score"]))
    assert not bad, f"arm count not recovered for {bad} (ok={ok})"


def test_arm_count_rejects_uniform_disc():
    """A rotationally symmetric body must not claim a nonzero arm count with
    high spectral concentration — the symmetry score must stay low."""
    v = np.zeros((S, S, S), np.float32)
    yy, xx = np.indices((S, S))
    disc = ((yy - C) ** 2 + (xx - C) ** 2) <= 30 ** 2
    v[disc, 2:6] = 1.0
    d = describe(v)
    assert d["sym_score"] < 0.5, d["sym_score"]


def test_components_and_debris():
    """Detached debris must be counted, and the largest body retained for shape."""
    v = np.zeros((S, S, S), np.float32)
    v[10:20, 10:20, 10:15] = 1.0
    v[70:72, 70:72, 70:72] = 1.0          # 8-voxel debris
    d = describe(v)
    assert d["n_comp3d"] == 2
    assert d["min_feature"] == 8
    assert d["n_vox"] == 500 + 8          # counts before debris pruning


def test_determinism():
    g = make_rotorcraft(6)
    a, b = describe(g.copy()), describe(g.copy())
    assert a == b


def test_tiny_but_nonempty():
    """A single voxel must not divide by zero anywhere."""
    v = np.zeros((S, S, S), np.float32)
    v[50, 50, 50] = 1.0
    d = describe(v)
    assert d["n_vox"] == 1 and d["ext_x"] == 1
    assert np.isfinite([d[k] for k in DESC_NAMES]).all()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL {name}: {e}")
    print("FAILURES:", fails)
    sys.exit(1 if fails else 0)