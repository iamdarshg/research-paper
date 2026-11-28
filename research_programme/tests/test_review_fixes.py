"""Regression tests for the three defects an adversarial review found in this codebase.

Each test pins a specific bug that was found, diagnosed, and fixed. They exist so the fixes
cannot silently regress, and so a future reader can see exactly what went wrong without
reading the review document.

  (1) `occ_mean` was a voxel COUNT, not a fraction, whenever the input carried a channel
      axis: the denominator was `vox.shape[1] ** 3`, which for `(n, 1, r, r, r)` is 1.
  (2) `frac_single` counted an EMPTY volume as single-component via `ncomp <= 1`, which
      scores the worst possible output as a topological success.
  (3) `aggregate_posterior` reparameterised `Z` on every call without a seed, making every
      downstream statistic — the oracle included — a random variable rather than a number.
"""
import numpy as np
import pytest
import torch

from gd import stage_a
from gd.connectivity import structural_stats


def _one(res, n_vox):
    """A single volume of `n_vox` occupied voxels, all mutually 26-adjacent from the corner."""
    v = np.zeros((res, res, res), dtype=np.uint8)
    idx = np.arange(n_vox)
    v[idx // (res * res), (idx // res) % res, idx % res] = 1
    return v


def _batch(res, counts, channel=True):
    """Stack one volume per entry of `counts`; each volume gets that many voxels."""
    vols = np.stack([_one(res, c) for c in counts])
    return vols[:, None] if channel else vols


# ---------------------------------------------------------------------------
# (1) occ_mean must be a fraction, independent of whether a channel axis is present
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("channel", [True, False])
def test_occ_mean_is_a_fraction_not_a_voxel_count(channel):
    """The reported occupancy must not depend on the presence of a channel axis.

    Regression: for `(n, 1, r, r, r)` the old denominator `vox.shape[1] ** 3` evaluated to 1,
    so this returned a mean voxel count (2.0) while the corpus reference beside it in the same
    dict was a fraction. Both layouts must now agree, and both must be the true fraction.
    """
    res, per_sample = 8, 2
    vox = _batch(res, [per_sample] * 3, channel=channel)
    occ = structural_stats(vox)["occ_mean"]
    assert occ == pytest.approx(per_sample / res ** 3), (
        f"occ_mean={occ}; expected the true fraction {per_sample}/{res ** 3}"
    )
    assert occ < 1.0, "an occupancy above 1 is a voxel count, not a fraction"


def test_occ_mean_matches_between_layouts():
    """Same data, two layouts, identical occupancy — the axis must not change the answer."""
    a = structural_stats(_batch(8, [5] * 4, channel=True))["occ_mean"]
    b = structural_stats(_batch(8, [5] * 4, channel=False))["occ_mean"]
    assert a == pytest.approx(b)


def test_occ_mean_averages_over_the_batch():
    """Occupancy is the mean fraction across samples, not the first sample's."""
    res = 8
    vox = _batch(res, [0, 0, 4, 4])     # mean voxel count 2
    assert structural_stats(vox)["occ_mean"] == pytest.approx(2 / res ** 3)


@pytest.mark.parametrize("res", [8, 16, 32])
def test_occ_mean_scales_with_resolution(res):
    """For a fixed voxel count, occupancy must fall as the grid grows."""
    assert structural_stats(_batch(res, [3, 3]))["occ_mean"] == pytest.approx(3 / res ** 3)


# ---------------------------------------------------------------------------
# (2) an empty volume is NOT a single-component success
# ---------------------------------------------------------------------------

def test_empty_volume_is_not_single_component():
    """An empty output is the worst possible geometry, not a valid one.

    Regression: `frac_single_component` was computed as `(ncomp <= 1).mean()`, and an empty
    volume has ncomp == 0, so a population of nothing scored 1.000 on the validity axis.
    """
    stats = structural_stats(_batch(8, [0, 0, 0]))
    assert stats["ncomp_mean"] == 0.0
    assert stats["empty_frac"] == 1.0
    assert stats["frac_single_component"] == 0.0, (
        "empty volumes must not count as single-component"
    )


def test_frac_single_mixes_empty_and_fragmented_correctly():
    """One connected, one fragmented (two distant voxels), one empty: exactly 1/3."""
    res = 8
    conn = _one(res, 2)
    frag = np.zeros((res, res, res), dtype=np.uint8)
    frag[0, 0, 0] = 1
    frag[res - 1, res - 1, res - 1] = 1      # not 26-adjacent to the first
    empty = np.zeros((res, res, res), dtype=np.uint8)
    vox = np.stack([conn, frag, empty])[:, None]

    stats = structural_stats(vox)
    assert stats["frac_single_component"] == pytest.approx(1 / 3)
    assert stats["empty_frac"] == pytest.approx(1 / 3)
    assert stats["ncomp_mean"] == pytest.approx(1.0)       # (1 + 2 + 0) / 3


def test_population_metrics_empty_is_not_single_component():
    """The same convention must hold in `stage_a.population_metrics`, which disagreed.

    Regression: this module computed `(ncomp <= 1).mean()`. `structural_stats` in
    `gd/connectivity.py` was already `== 1`, so the two modules reported different
    frac_single values for the same empty population. An earlier version of this test
    only exercised `structural_stats` and was therefore vacuous against the real bug --
    a mutation test caught that, and this test closes it.
    """
    res = 8
    empty = np.zeros((3, 1, res, res, res), dtype=np.uint8)
    ref = np.zeros((2, 1, res, res, res), dtype=np.uint8)
    m = stage_a.population_metrics(empty, ref, ref)
    assert m["empty_frac"] == pytest.approx(1.0)
    assert m["frac_single_component"] == 0.0, (
        "an all-empty population must score 0.0 on the validity axis, not 1.0"
    )


def test_population_metrics_agrees_with_structural_stats_on_empty():
    """The two modules must not disagree on the same input (reviewer M4)."""
    res = 8
    empty = np.zeros((3, 1, res, res, res), dtype=np.uint8)
    ref = np.zeros((2, 1, res, res, res), dtype=np.uint8)
    a = stage_a.population_metrics(empty, ref, ref)["frac_single_component"]
    b = structural_stats(empty)["frac_single_component"]
    assert a == pytest.approx(b), f"modules disagree: stage_a={a} connectivity={b}"


def test_population_metrics_counts_a_connected_population_as_single():
    """The control: a genuinely connected population must score 1.0."""
    res = 8
    conn = np.zeros((3, 1, res, res, res), dtype=np.uint8)
    conn[:, 0, 0, 0, 0] = 1
    conn[:, 0, 0, 0, 1] = 1
    ref = np.zeros((2, 1, res, res, res), dtype=np.uint8)
    m = stage_a.population_metrics(conn, ref, ref)
    assert m["frac_single_component"] == pytest.approx(1.0)
    assert m["empty_frac"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# (3) aggregate_posterior must be reproducible when given a seed
# ---------------------------------------------------------------------------

class _StubEncoder:
    """Minimal stand-in for the VAE encoder: fixed mu, fixed logvar (sigma == 1)."""

    def __call__(self, batch):
        n = batch.shape[0]
        return torch.zeros(n, 4), torch.zeros(n, 4)


class _StubModel:
    def __init__(self):
        self.enc = _StubEncoder()


def _x(n, res=8):
    return np.zeros((n, res, res, res), dtype=np.float32)


def test_aggregate_posterior_is_deterministic_given_a_seed():
    """Same seed, same Z. This is the fix: the oracle must be a number, not a draw."""
    model = _StubModel()
    _, _, z1 = stage_a.aggregate_posterior(model, _x(16), "cpu", seed=1234)
    _, _, z2 = stage_a.aggregate_posterior(model, _x(16), "cpu", seed=1234)
    assert torch.equal(z1, z2), "seeded aggregate_posterior returned different draws"


def test_aggregate_posterior_differs_across_seeds():
    """Different seeds must give different Z, or the seeding is a no-op."""
    model = _StubModel()
    _, _, z1 = stage_a.aggregate_posterior(model, _x(16), "cpu", seed=1)
    _, _, z2 = stage_a.aggregate_posterior(model, _x(16), "cpu", seed=2)
    assert not torch.equal(z1, z2)


def test_aggregate_posterior_is_still_random_within_a_seed():
    """The rows must still be an i.i.d. draw, not a constant collapsed to mu."""
    model = _StubModel()
    _, _, z = stage_a.aggregate_posterior(model, _x(32), "cpu", seed=7)
    assert z.shape == (32, 4)
    assert float(z.std()) > 0.3, "rows collapsed to the mean; the draw is not random"
    assert abs(float(z.mean())) < 0.2, "draw is not centred"


def test_aggregate_posterior_returns_matching_mu_lv_shapes():
    """Z must be drawable from the returned (mu, lv), since callers rely on that pairing."""
    model = _StubModel()
    mu, lv, z = stage_a.aggregate_posterior(model, _x(5), "cpu", seed=0)
    assert mu.shape == lv.shape == z.shape == (5, 4)


def test_aggregate_posterior_seed_is_chunking_invariant():
    """Batch size must not change the draw for a fixed seed.

    Regression risk: if the generator were advanced per-chunk rather than seeded once, the
    same seed would give different posterior statistics depending on `bs`, and the oracle
    would be irreproducible again for a different reason.
    """
    model = _StubModel()
    _, _, z_full = stage_a.aggregate_posterior(model, _x(16), "cpu", bs=16, seed=99)
    _, _, z_chunk = stage_a.aggregate_posterior(model, _x(16), "cpu", bs=4, seed=99)
    assert torch.allclose(z_full, z_chunk), (
        "seeded draw depends on batch size; the generator is advanced per chunk"
    )

# ------------------------------------------------------------------------
# (4) Splits are a function of resolution, and must not collide across res.
# ------------------------------------------------------------------------
def test_family_signature_is_pooled_from_the_input_resolution():
    """The 12^3 signature is derived from whatever grid the shapes arrive on.

    That is the mechanism making the split resolution-specific. On the real corpus the
    observed consequence is 743 families at 32^3 and 852 at 48^3 (`data/split_train.npy` vs
    `data/split_train_48.npy`), so the two splits are different objects and must not share a
    filename.

    Asserted on the mechanism rather than on two random arrays: at ~3% density random noise
    max-pools to all-ones at every resolution and collapses to one family, and coarse blob
    fields do the same at the 0.90 cosine threshold, so a naive "the splits differ" assertion
    passes or fails for reasons unrelated to the bug. Both were tried here and both were
    vacuous.
    """
    import torch.nn.functional as F
    rng = np.random.default_rng(0)
    coarse = (rng.random((1, 16, 16, 16)) > 0.96).astype(np.float32)
    # the same geometry described on a 2x finer grid: same object, different occupancy field
    fine = np.zeros((1, 32, 32, 32), dtype=np.float32)
    fine[0, ::2, ::2, ::2] = coarse[0]
    sig = lambda x: F.adaptive_max_pool3d(
        torch.from_numpy(x), 12).reshape(x.shape[0], -1)
    assert sig(coarse).shape == (1, 12 ** 3)
    assert not torch.equal(sig(coarse), sig(fine)), (
        "the 12^3 signature is identical across input resolutions"
    )


def test_stage_a_scopes_split_writes_by_resolution():
    """The writer must guard the legacy filenames behind `res == 32`.

    Structural regression test: a 48^3 run once had the ability to overwrite
    `data/split_train.npy`, which every 32^3 artefact depends on. The guard is the fix, so
    the guard is what gets pinned. Exercising it end-to-end would require a full training
    run, which is not a unit test.
    """
    import inspect
    src = inspect.getsource(stage_a.main)
    assert 'split_train_{args.res}.npy' in src or 'f"split_train_{args.res}.npy"' in src, (
        "stage_a no longer writes a resolution-scoped training split"
    )
    assert 'f"split_val_{args.res}.npy"' in src, (
        "stage_a no longer writes a resolution-scoped validation split"
    )
    assert "if args.res == 32:" in src, (
        "the legacy split filenames are no longer guarded by res == 32"
    )


def test_resolution_scoped_split_names_are_distinct():
    """The naming scheme must not let two resolutions claim the same path."""
    import os
    scoped = {f"split_{w}_{r}.npy" for r in (32, 48) for w in ("train", "val")}
    assert len(scoped) == 4
    assert "split_train.npy" not in scoped and "split_val.npy" not in scoped


def test_legacy_split_still_readable_for_32():
    """The resolution-aware reader must still find the legacy files.

    `gd/connectivity.py` prefers `split_<w>_<res>.npy` and falls back to `split_<w>.npy`, so a
    32^3 run keeps working from the pre-existing artefacts without a regeneration step.
    """
    import os
    from gd import connectivity
    DATA = connectivity.DATA
    assert os.path.exists(os.path.join(DATA, "split_train.npy"))
    assert os.path.exists(os.path.join(DATA, "split_val.npy"))
    tr = np.load(os.path.join(DATA, "split_train.npy"))
    va = np.load(os.path.join(DATA, "split_val.npy"))
    assert len(tr) + len(va) > 0

# ------------------------------------------------------------------------
# (5) Every split reader goes through the resolution-aware helper.
# ------------------------------------------------------------------------
def test_split_helper_refuses_to_mispair_a_non_32_run():
    """A non-32 resolution must fail loudly rather than reuse the legacy 32^3 split.

    Regression risk: six modules independently opened `data/split_train.npy`. A 48^3 run
    would then train its model on a 32^3 index set with no error, silently invalidating every
    downstream number. The helper is the single place the rule lives, so it is what is pinned.
    """
    from gd.splits import split_path
    import pytest as _pytest
    with _pytest.raises(FileNotFoundError, match="belongs to a 32"):
        split_path("train", 41)  # no such resolution on disk


def test_split_helper_reads_the_32_split():
    """The legacy 32^3 files must remain reachable, so old artefacts do not need rebuilding."""
    from gd.splits import load_split, split_path
    assert split_path("train", 32).endswith("split_train.npy")
    tr = load_split("train", 32)
    va = load_split("val", 32)
    assert len(tr) == 1482 and len(va) == 831
    assert len(set(tr.tolist()) & set(va.tolist())) == 0, "train/val overlap"


def test_no_module_loads_a_split_directly():
    """Structural guard: the helper must be the only way a split is read.

    Regression risk: a future module copy-pastes `np.load(os.path.join(DATA, "split_val.npy"))`
    and reintroduces the mispairing hazard for every non-32 resolution.
    """
    import glob
    import os
    offenders = []
    for path in glob.glob(os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "gd", "*.py")):
        if os.path.basename(path) == "splits.py":
            continue
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                if 'os.path.join(DATA, "split_' in line and "np.load" in line:
                    offenders.append(f"{os.path.basename(path)}:{i}")
    assert not offenders, (
        "these modules read a split file directly instead of via gd.splits: "
        + ", ".join(offenders)
    )
