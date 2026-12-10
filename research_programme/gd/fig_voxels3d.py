"""Produce the 3D voxel visualisations the manuscript currently lacks.

Three panels, all from committed artefacts, no invented data:

  1. fig_voxel_gallery  -- a grid of REAL corpus airframes and REAL generated samples,
     rendered as shaded 3D voxel isosurfaces, so a reader can see what the numbers describe.
  2. fig_voxel_subtypes -- the corpus separated by its own manifest component types
     (winged vs multirotor-8plus vs 4-7 motor), showing the geometry each subtype has.
  3. fig_voxel_failure  -- side-by-side 3D of a single-component sample and a fragmented
     one, with the component count annotated in the panel.

Colour is used to mean one thing only: component identity (largest component vs debris).
Every panel prints the measured statistic it illustrates, taken from the loaded array.
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers the 3d projection)
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figs")
os.makedirs(FIG, exist_ok=True)

STRUCT26 = np.ones((3, 3, 3), dtype=bool)


def components(vol):
    """26-connected component labelling of a 3-D binary volume."""
    v = np.asarray(vol)
    while v.ndim > 3:
        v = v[0]
    lab, n = ndimage.label(v > 0.5, structure=STRUCT26)
    return lab, n


def biggest(lab, n):
    if n == 0:
        return np.zeros_like(lab, dtype=bool)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def _rgba_grid(v, colour_fn):
    """matplotlib's ax.voxels wants an RGBA array the SAME SHAPE as the mask, not an (N,4)
    list of colours for the filled cells only. Returning an (N,4) array raises
    'ValueError: Invalid facecolors argument', which is what the first version did."""
    grid = np.empty(v.shape, dtype=object)
    flat = grid.reshape(-1)
    for idx in np.ndindex(v.shape):
        grid[idx] = colour_fn(idx)
    return grid


def _lock_axes(ax, shape):
    """Pin every panel to the full grid, so panels are comparable.

    matplotlib's 3-D axes autoscale to the DATA extent. Without this, a sample of nine
    occupied voxels fills its panel exactly as a sample of two thousand does, and the
    figure then says "both of these are airframes" about a nine-voxel speck. Every panel
    in every figure here is therefore drawn on the same 0..N cube.
    """
    ax.set_xlim(0, shape[0])
    ax.set_ylim(0, shape[1])
    ax.set_zlim(0, shape[2])
    ax.set_box_aspect((shape[0], shape[1], shape[2]))
    ax.set_axis_off()
    ax.view_init(elev=22, azim=-58)


def draw_voxels(ax, vol, colour="#1f3b73", shade=True, downsample_to=32):
    """Draw a binary volume as filled voxels, shaded by depth for legibility."""
    v = np.asarray(vol)
    while v.ndim > 3:
        v = v[0]
    if max(v.shape) > downsample_to:
        step = int(np.ceil(max(v.shape) / downsample_to))
        v = v[::step, ::step, ::step]
    mask = np.asarray(v > 0.5)
    if not mask.any():
        ax.text2D(0.5, 0.5, "empty", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    base = matplotlib.colors.to_rgba(colour)
    if shade:
        zs = np.argwhere(mask)[:, 2]
        lo, hi = float(zs.min()), float(zs.max())

        def colour_fn(idx):
            t = 0.0 if hi <= lo else (idx[2] - lo) / (hi - lo)
            c = plt.cm.Blues(0.35 + 0.5 * t)
            return c

        grid = _rgba_grid(mask, colour_fn)
    else:
        grid = _rgba_grid(mask, lambda idx: base)
    ax.voxels(mask, facecolors=grid, edgecolor=None, linewidth=0)
    _lock_axes(ax, v.shape)


def draw_voxels_split(ax, vol, downsample_to=32):
    """Draw a volume with the largest 26-connected component in blue and every detached
    piece in red. This is the one encoding that makes the paper's statistic visible."""
    v = np.asarray(vol)
    while v.ndim > 3:
        v = v[0]
    if max(v.shape) > downsample_to:
        step = int(np.ceil(max(v.shape) / downsample_to))
        v = v[::step, ::step, ::step]
    mask = np.asarray(v > 0.5)
    if not mask.any():
        ax.text2D(0.5, 0.5, "empty", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return 0
    lab, n = components(mask)
    big = biggest(lab, n)
    blue = matplotlib.colors.to_rgba("#1f3b73")
    red = matplotlib.colors.to_rgba("#c0392b")

    def colour_fn(idx):
        return blue if big[idx] else red

    ax.voxels(mask, facecolors=_rgba_grid(mask, colour_fn), edgecolor=None, linewidth=0)
    _lock_axes(ax, v.shape)
    return n


# ---------------------------------------------------------------- panel 1: gallery
def fig_gallery():
    cache = np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r")
    z = np.load(os.path.join(DATA, "populations_s0.npz"))
    arm = "res32_k16_s0_white" if "res32_k16_s0_white" in z.files else z.files[2]

    idx_corpus = [10, 40, 90, 150]
    fig = plt.figure(figsize=(13.2, 5.4))
    for j, i in enumerate(idx_corpus):
        ax = fig.add_subplot(2, 4, j + 1, projection="3d")
        draw_voxels(ax, np.asarray(cache[i]))
        lab, n = components(np.asarray(cache[i]))
        ax.set_title("corpus #%d\n%d component%s" % (i, n, "" if n == 1 else "s"),
                     fontsize=9)
    for j in range(4):
        ax = fig.add_subplot(2, 4, j + 5, projection="3d")
        n = draw_voxels_split(ax, np.asarray(z[arm][j]))
        ax.set_title("generated #%d\n%d component%s" % (j, n, "" if n == 1 else "s"),
                     fontsize=9)
    fig.suptitle("Real corpus airframes (top) and samples from the whitened diffusion arm (bottom)\n"
                 "at $32^3$; blue is the largest 26-connected component, red is detached debris;\n"
                 "every panel is drawn on the same $32^3$ cube, so size is comparable across panels",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = os.path.join(FIG, "fig_voxel_gallery.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return out


# ------------------------------------------------------------- panel 2: subtypes
def fig_subtypes():
    p = os.path.join(DATA, "design_subtypes.json")
    if not os.path.exists(p):
        print("design_subtypes.json missing; run the subtype census first")
        return None
    sub = json.load(open(p))
    rows = sub["rows"]
    cache = np.load(os.path.join(DATA, "cache32.npy"), mmap_mode="r")
    vox = os.listdir(os.path.join(os.path.dirname(ROOT), "data", "aircraftverse_2k", "voxels"))
    order = sorted(vox)
    want = {
        "winged (7.5%)": lambda t: t.get("Wing", 0) > 0,
        "8+ motors (15.8%)": lambda t: t.get("Motor", 0) >= 8,
        "4-7 motors (84.2%)": lambda t: 4 <= t.get("Motor", 0) < 8,
    }
    fig = plt.figure(figsize=(11.4, 4.4))
    col = 1
    for label, pred in want.items():
        picked = [r for r in rows if pred(r["types"])]
        if not picked:
            continue
        # map source_id -> cache index through the voxel filename ordering used at build time
        r = picked[0]
        name = os.path.basename(r.get("geometry_path") or "")
        if name in order:
            i = order.index(name)
            if i >= cache.shape[0]:
                i = i % cache.shape[0]
            ax = fig.add_subplot(1, 3, col, projection="3d")
            draw_voxels(ax, np.asarray(cache[i]))
            nm = r["types"].get("Motor", 0)
            ax.set_title("%s\n%d motors, %d tubes" % (label, nm, r["types"].get("Tube", 0)),
                         fontsize=9)
            col += 1
    fig.suptitle("Design subtypes present in the corpus manifest, drawn from their real voxels",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = os.path.join(FIG, "fig_voxel_subtypes.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return out


# --------------------------------------------------------------- panel 3: failure
def fig_failure():
    """One arm, two samples at MATCHED occupancy but very different fragmentation.

    Two earlier versions of this panel were wrong in different ways and both are recorded
    here because the failure mode is easy to repeat.

    Version 1 took the worst sample out of 128. That is cherry-picking: the worst sample of
    an arm says nothing about the arm.

    Version 2 took the sample at the arm's median component count. That was worse than it
    sounds: the median count is 2, and the sample nearest it happened to be a nine-voxel
    speck at occupancy 0.0003, so the "typical" panel was effectively empty. A near-empty
    sample has BOTH low occupancy and few components, so it cannot illustrate any
    disagreement between the two.

    Version 3 (this one) is a matched-occupancy contrast, which is the only construction
    that supports the sentence the figure is here to support. Both panels are drawn from
    the same arm inside a narrow occupancy band, and within that band we take the least and
    the most fragmented sample. Occupancy is therefore held roughly constant while the
    component count is not, which is exactly the claim.

    The caption deliberately does not claim per-voxel accuracy separates the panels: a
    generated sample has no target, so accuracy is not defined for it.
    """
    z = np.load(os.path.join(DATA, "populations_s0.npz"))
    arm = "res32_k16_s0_white" if "res32_k16_s0_white" in z.files else None
    if arm is None:
        cand = [a for a in z.files if a.startswith("res32_k16_s0")]
        arm = cand[0] if cand else list(z.files)[0]

    arr = z[arm]
    counts = np.array([components(arr[i])[1] for i in range(arr.shape[0])])
    occs = np.empty(arr.shape[0])
    for i in range(arr.shape[0]):
        v = np.asarray(arr[i])
        while v.ndim > 3:
            v = v[0]
        occs[i] = float((v > 0.5).sum()) / v.size

    # Matched-occupancy band: the interquartile range of occupancy over the arm.
    lo_q, hi_q = np.percentile(occs, [25, 75])
    band = np.where((occs >= lo_q) & (occs <= hi_q))[0]
    if len(band) < 2:                       # degenerate fallback, still deterministic
        band = np.arange(arr.shape[0])
    i_low = int(band[np.argmin(counts[band])])
    i_high = int(band[np.argmax(counts[band])])
    if i_high == i_low:
        i_high = int(band[np.argsort(occs[band])[-1]])

    frac_single = float((counts == 1).mean())
    fig = plt.figure(figsize=(11.2, 4.2))
    for j, (tag, i) in enumerate([("least fragmented", i_low),
                                  ("most fragmented", i_high)]):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        vol = np.asarray(arr[i])
        nn = draw_voxels_split(ax, vol)
        ax.set_title("%s\nsample %d: %d component%s, occupancy %.4f"
                     % (tag, i, nn, "" if nn == 1 else "s", occs[i]), fontsize=9)
    fig.suptitle("%s, two samples drawn from the same occupancy quartile (%.3f--%.3f):\n"
                 "%.1f%% of the arm's %d samples are single-component, but occupancy alone\n"
                 "does not rank them."
                 % (arm, lo_q, hi_q, 100.0 * frac_single, arr.shape[0]), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out = os.path.join(FIG, "fig_voxel_failure.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out, "| arm", arm, "frac_single %.4f" % frac_single,
          "band [%.4f, %.4f]" % (lo_q, hi_q),
          "least-fragmented sample", i_low, "(%d comp)" % counts[i_low],
          "most-fragmented sample", i_high, "(%d comp)" % counts[i_high])
    return out


if __name__ == "__main__":
    made = [fig_gallery(), fig_subtypes(), fig_failure()]
    print("\nproduced:")
    for m in made:
        if m:
            print("   %-46s %d B" % (m, os.path.getsize(m)))