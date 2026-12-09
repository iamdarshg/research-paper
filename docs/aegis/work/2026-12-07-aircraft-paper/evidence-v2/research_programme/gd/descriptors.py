"""Geometry descriptor suite for the AircraftVerse multirotor voxel corpus.

Every descriptor here is deterministic and depends only on the occupancy grid.
They were designed after inspecting the corpus: the objects are multirotor UAVs
(central hub, radial arms, rotor discs), NOT fixed-wing aircraft. Descriptors
that presume wings (span, sweep, taper, thickness) are therefore replaced by
topology-aware ones (arm count, rotor radius, hub radius, rotational symmetry).

Conventions
-----------
Voxel arrays are (96,96,96) float32 in {0,1}. Axis 0 and 1 are the horizontal
plane (axis 0 = "x", axis 1 = "y"), axis 2 is vertical ("z"). For a rotorcraft
the natural planform view is the max-projection along z.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# --- descriptor names, in the canonical vector order -------------------------
DESC_NAMES = [
    "occ",            # occupied fraction of the 96^3 grid
    "n_vox",          # occupied voxel count
    "ext_x",          # bounding box extent along x (voxels)
    "ext_y",          # bounding box extent along y
    "ext_z",          # bounding box extent along z
    "aspect_xy",      # ext_x / ext_y  (1.0 => square planform)
    "flatness",       # ext_z / max(ext_x, ext_y)
    "n_comp3d",       # 3D connected components (26-connectivity)
    "n_comp_top",     # 2D connected components in the planform projection
    "n_arms",         # dominant rotational harmonic / radial appendage count
    "sym_score",      # spectral concentration of the angular occupancy profile
    "rotor_r",        # outer radius of occupied planform (voxels)
    "hub_r",          # radius of the solid central hub (voxels)
    "hub_fill",       # fill fraction of the disc r<hub_r
    "ring_fill",      # fill fraction of the annulus 0.55*r_out .. r_out
    "arm_width",      # median radial thickness of the arms (voxels)
    "solidity",       # occupancy / convex-hull-area proxy in planform
    "z_center",       # vertical centroid (voxels)
    "z_spread",       # vertical standard deviation (voxels)
    "min_feature",    # smallest connected component size (voxels), 0 if single
]


def _bbox(v: np.ndarray):
    nz = np.argwhere(v > 0.5)
    if nz.size == 0:
        return None, None
    return nz.min(0), nz.max(0)


def _angular_profile(top: np.ndarray, centre, n_bins=180):
    """Occupancy fraction as a function of polar angle about `centre`."""
    ys, xs = np.nonzero(top > 0.5)
    if ys.size == 0:
        return np.zeros(n_bins), 0.0
    dy = ys - centre[0]
    dx = xs - centre[1]
    r = np.hypot(dy, dx)
    th = np.arctan2(dy, dx)
    bins = ((th + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    prof = np.zeros(n_bins)
    np.add.at(prof, bins, 1.0)
    rmax = float(r.max()) if r.size else 0.0
    # normalise by the count expected in a full annulus of the same radius set
    if prof.max() > 0:
        prof = prof / prof.max()
    return prof, rmax


def _arm_count(prof: np.ndarray):
    """Dominant rotational harmonic of the angular occupancy profile.

    A k-arm rotorcraft produces k peaks around the circle, so the k-th Fourier
    harmonic dominates. We search harmonics 1..12 and return the argmax together
    with the spectral concentration (share of non-DC power in that harmonic).
    """
    if prof.size < 8 or prof.sum() <= 0:
        return 0.0, 0.0
    f = np.fft.rfft(prof)
    power = np.abs(f) ** 2
    total = power[1:].sum()
    if total <= 0:
        return 0.0, 0.0
    hi = min(12, power.size - 1)
    k = int(np.argmax(power[1:hi + 1]) + 1)
    return float(k), float(power[k] / total)


def _radial_fill(top: np.ndarray, centre, radii):
    """Fill fraction inside each disc of the given radius."""
    ys, xs = np.nonzero(top > 0.5)
    if ys.size == 0:
        return np.zeros(len(radii))
    r = np.hypot(ys - centre[0], xs - centre[1])
    out = np.zeros(len(radii))
    grid = np.indices(top.shape)
    gr = np.hypot(grid[0] - centre[0], grid[1] - centre[1])
    for i, rad in enumerate(radii):
        disc = gr <= rad
        denom = disc.sum()
        out[i] = (top[disc] > 0.5).sum() / max(denom, 1)
    return out


def describe(v: np.ndarray) -> dict:
    v = (v > 0.5).astype(np.uint8)
    d = {k: 0.0 for k in DESC_NAMES}
    lo, hi = _bbox(v)
    if lo is None:
        return d
    ext = (hi - lo + 1).astype(float)
    d["occ"] = float(v.mean())
    d["n_vox"] = float(v.sum())
    d["ext_x"], d["ext_y"], d["ext_z"] = ext
    d["aspect_xy"] = float(ext[0] / max(ext[1], 1))
    d["flatness"] = float(ext[2] / max(ext[0], ext[1]))

    lab3, n3 = ndimage.label(v, structure=np.ones((3, 3, 3)))
    d["n_comp3d"] = float(n3)
    if n3 > 0:
        sizes = np.bincount(lab3.ravel())[1:]
        d["min_feature"] = float(sizes.min())
    # the largest 3D body defines the shape; ignore detached debris below
    if n3 > 1:
        sizes = np.bincount(lab3.ravel())[1:]
        big = int(np.argmax(sizes)) + 1
        v = (lab3 == big).astype(np.uint8)

    top = v.max(axis=2)
    lab2, n2 = ndimage.label(top, structure=np.ones((3, 3)))
    d["n_comp_top"] = float(n2)

    cen = ndimage.center_of_mass(top)
    prof, rmax = _angular_profile(top, cen)
    k, conc = _arm_count(prof)
    d["n_arms"], d["sym_score"] = k, conc
    d["rotor_r"] = rmax

    if rmax > 0:
        rs = np.linspace(0.1 * rmax, rmax, 10)
        fills = _radial_fill(top, cen, rs)
        # hub radius = largest radius still >= 60% filled
        hub = 0.0
        for rad, f in zip(rs, fills):
            if f >= 0.60:
                hub = float(rad)
        d["hub_r"] = hub
        d["hub_fill"] = float(fills[0])
        d["ring_fill"] = float(np.mean(fills[-3:]))
        # solidity: occupied planform area vs the area of an ideal convex disc
        d["solidity"] = float((top > 0.5).sum() / max(np.pi * rmax ** 2, 1))

    # arm width proxy: occupied area / (n_arms * mean arm length)
    if d["n_arms"] > 0 and d["rotor_r"] > d["hub_r"]:
        arm_len = d["rotor_r"] - d["hub_r"]
        area = float((top > 0.5).sum())
        d["arm_width"] = float(area / max(d["n_arms"] * arm_len, 1))

    zs = np.nonzero(v.any(axis=(0, 1)))[0]
    if zs.size:
        wz = v.sum(axis=(0, 1)).astype(float)
        tot = wz.sum()
        zc = float((zs * wz[zs]).sum() / max(tot, 1))
        d["z_center"] = zc
        d["z_spread"] = float(np.sqrt(((zs - zc) ** 2 * wz[zs]).sum() / max(tot, 1)))
    return d


def to_vector(d: dict) -> np.ndarray:
    return np.array([d[k] for k in DESC_NAMES], dtype=np.float64)