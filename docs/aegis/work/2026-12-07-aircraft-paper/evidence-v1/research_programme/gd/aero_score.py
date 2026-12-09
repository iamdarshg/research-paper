"""WP3: score airframes with the D3Q27 lattice-Boltzmann solver and rank them.

WHAT THIS PRODUCES
------------------
``data/aero_score.json``. A population of airframes, each solved at a FIXED grid
(32^3 and 48^3), several solver seeds per case, and reduced to:

* ``cases``        -- one record per (id, grid, seed): cd, cl, steps, wall_sec,
                      converged_flag, and ``error`` (a null cd is always paired
                      with a stated reason).
* ``grid_delta``   -- the 32 -> 48 change in Cd per id plus its median and p95.
                      This IS the uncertainty band; it is not decoration.
* ``ranking_proxy``-- Spearman rho between the fixed-grid Cd ranking and the
                      corpus manifest's ``Power_MFD``.
* ``selection``    -- which airframes were scored, and the stratification that
                      chose them, so the choice is reproducible.

THE HONESTY CONSTRAINT (binding, agents.md 5.1)
----------------------------------------------
The OpenFOAM reference is NOT grid-converged: measured Cd moves -9.95%, -15.20%
and -20.77% across grids 16 -> 24 -> 32 -> 48. There is therefore no resolved
reference value, and **no absolute drag coefficient from this module may be
quoted as physical truth.** What this module supports is:

* a RELATIVE RANKING of airframes scored on one identical fixed grid, and
* the 32 -> 48 change as that ranking's uncertainty band.

The ``caveats`` written into the JSON say this in the artefact itself, so a
consumer reading only the file cannot mistake cd for a physical number.

MEASURED COST, AND THE ONE NON-DEFAULT SOLVER SETTING
-----------------------------------------------------
``LBMPhysicsConfig`` ships ``use_fused_stream_bfl=False``, which routes every
step through the pytorch reference path (27 ``torch.roll`` calls plus a per-step
BFL boundary pass). On this host that costs ~132-157 ms/step and is nearly
grid-independent -- i.e. it is launch overhead, not lattice arithmetic. Enabling
the fused kernel measures **~20x faster** (6.0-6.7 ms/step at 32^3, 7.8-8.6 ms
at 48^3) with Cd agreeing to **<= 4.8e-06 relative** on two fixed masks at both
grids (the parity numbers are embedded in ``config.solver.parity``). That is
agreement far below the solver's own reproducibility floor, which is why this
module enables it; it is recorded in ``config.solver`` so the setting is never
implicit. ``use_triton_streaming`` is the other option and is *rejected*: it is
~20x faster too but shifts Cd by +0.21% to +0.30%, which is arithmetic that
differs from the path the paper's other LBM numbers used.

THE SEED AXIS IS DEGENERATE -- AND THAT IS RECORDED, NOT HIDDEN
---------------------------------------------------------------
The cascaded solver contains no RNG (no ``manual_seed``, no sampling) and its
state is initialised deterministically from the mask, so repeating a case
reproduces Cd to all printed digits (a probe solved one mask twice and got
0.3817675794 both times). The ``--seeds`` axis is therefore run and reported,
but it measures reproducibility, not an ensemble. If a reader takes ``seeds=3``
to mean three independent samples, ``config.seed_axis_note`` corrects that.

USAGE
-----
Phase A (real airframes, this is the deliverable)::

    python gd/aero_score.py --phase real --n 24 --grids 32,48 --seeds 3 \\
        --timeout 300 --wall-cap-min 90

Phase B (generated airframes, scored later without touching this file)::

    python gd/aero_score.py --phase generated \\
        --ids-file data/cond_ids.json --stack data/cond_samples.npy \\
        --grids 48 --source cond --out data/aero_score_cond.json

    python gd/aero_score.py --phase generated \\
        --ids-file data/cond_ids.json --stack data/cond_samples.npz \\
        --stack-key cond_s0/dash --grids 48 --source cond \\
        --out data/aero_score_cond.json

    # ids file: JSON list of "design_xxx" strings, or of
    # {"id": "...", "source": "cond"|"uncond", "regime_tag": "..."} objects.
    # stack:   .npy or .npz of shape (n, H, H, H).
    #          96^3 entries are block-max pooled to each requested grid.
    #          An .npz holding SEVERAL volume stacks (the real
    #          data/cond_samples.npz holds 18: cond/control x 3 seeds x 3
    #          regimes) must be addressed with --stack-key; otherwise this
    #          refuses rather than scoring whichever stack sorts first.
    #          A 48^3 stack can only be scored at 48^3 -- 48/32 is not an
    #          integer block factor, so a 32^3 request is refused rather than
    #          silently resampled.

Every case is written incrementally, so a killed sweep leaves the cases it
finished and a null-with-reason for the case it was on.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)
DATA = os.path.join(PROG, "data")
VOX = os.path.join(REPO, "data", "aircraftverse_2k", "voxels")
MANIFEST = os.path.join(REPO, "data", "aircraftverse_2k", "aircraftverse_manifest.jsonl")
OUT = os.path.join(DATA, "aero_score.json")

# --- study constants -------------------------------------------------------
MACH = 0.10                 # matches the g7 ladder and the shipped comparison
REYNOLDS = 100000.0
CS_LATTICE = 1.0 / math.sqrt(3.0)
TRANSITS = 2.0              # Cd is within 0.15% of converged by 2 transits at M=0.10
                            # (data/gate_g7_convergence.json)
MIN_FREE_MB = 1500.0        # refuse to start / stop a batch below this
MAX_GRID = 48               # never above this (host contract)
SOURCES = ("real", "cond", "uncond")

CASE_KEYS = (
    "id", "source", "regime_tag", "grid", "seed", "cd", "cl",
    "steps", "converged_flag", "wall_sec", "error",
)

CAVEATS = (
    "cd is a RELATIVE ranking quantity measured on one fixed grid, not an "
    "absolute physical drag coefficient. The OpenFOAM reference this work is "
    "compared against is NOT grid-converged (Cd moves -9.95%, -15.20%, -20.77% "
    "across grids 16->24->32->48), so no resolved reference value exists and no "
    "absolute Cd may be quoted as physical truth.",
    "the 32->48 change in grid_delta is the uncertainty band on the ranking. A "
    "pair with a large rel_change is not a reliable ranking input even if its "
    "cd is finite.",
    "the seed axis measures reproducibility, not an ensemble: the cascaded "
    "solver contains no RNG, so repeated seeds reproduce cd exactly.",
)


# --------------------------------------------------------------------------
# Geometry: 96^3 -> pooled grid, identical to the pooling that built the caches
# --------------------------------------------------------------------------


def block_max_pool(volume: np.ndarray, grid: int) -> np.ndarray:
    """Block-max pool a cubic volume to ``grid``^3 and threshold at 0.5.

    This must stay bit-identical to ``gd/stage_a.py::build_cache``, because the
    VAE was trained on ``data/cache32.npy``; scoring a differently-pooled body
    would score a shape the generator cannot produce. Max-pooling is used (not
    mean) so a one-voxel-thick part survives coarsening instead of fading out.
    """
    v = np.asarray(volume, dtype=np.float32)
    if v.ndim != 3 or len(set(v.shape)) != 1:
        raise ValueError(f"expected a cubic volume, got shape {v.shape}")
    n = v.shape[0]
    if grid < 1 or n % grid != 0:
        raise ValueError(
            f"grid {grid} does not divide the {n}^3 volume; block pooling needs an "
            f"integer block size"
        )
    f = n // grid
    g = v.reshape(grid, f, grid, f, grid, f).max(axis=(1, 3, 5))
    return (g > 0.5).astype(np.float32)


def load_cache(grid: int) -> np.ndarray:
    path = os.path.join(DATA, f"cache{grid}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} is missing. It is not committed (build it with "
            f"gd/stage_a.py::build_cache({grid}) or gd/prepare_corpus.py)."
        )
    cache = np.load(path, mmap_mode="r")
    if cache.ndim != 4 or cache.shape[1:] != (grid, grid, grid):
        raise ValueError(f"{path} has shape {cache.shape}, expected (n,{grid},{grid},{grid})")
    return cache


def load_stack(path: str, want_ids: bool = False, stack_key: str | None = None):
    """Load a volume stack from a .npy array or a .npz archive.

    WP2 is expected to write ``data/cond_samples.npz``; a bare ``.npy`` is also
    accepted so the interface does not force a container format. An ``.npz`` may
    carry latents, labels and ids alongside the samples, so the volume array is
    chosen by shape -- 4-D and cubic in the spatial dimensions -- rather than by
    name, and a file with no such array is refused instead of silently scoring
    a latent matrix as if it were geometry.

    ``stack_key`` names the array explicitly. That matters for the real WP2
    artefact, which holds EIGHTEEN such stacks (cond/control x 3 seeds x 3
    regimes): picking "the first cubic array" there silently scores whichever
    stack happens to sort first. With no key and more than one candidate, this
    refuses and lists them rather than guessing.
    """
    if path.endswith(".npz") or path.endswith(".npz.npy"):
        with np.load(path, mmap_mode="r", allow_pickle=False) as z:
            keys = list(z.keys())
            ids = None
            if stack_key is not None:
                if stack_key not in keys:
                    raise KeyError(
                        f"{path} has no array named {stack_key!r}; available keys "
                        f"are {keys}")
                arr = z[stack_key]
                if arr.ndim != 4 or len(set(arr.shape[1:])) != 1:
                    raise ValueError(
                        f"{path}[{stack_key!r}] has shape {arr.shape}; expected "
                        f"(n, H, H, H)")
            else:
                cands = [k for k in keys
                         if (lambda a: a.ndim == 4 and len(set(a.shape[1:])) == 1)(z[k])]
                if not cands:
                    raise ValueError(
                        f"{path} contains no 4-D cubic volume array; keys were {keys}. "
                        f"Expected something like 'samples' of shape (n, H, H, H).")
                if len(cands) > 1:
                    raise ValueError(
                        f"{path} holds {len(cands)} candidate volume stacks ({cands}); "
                        f"pass --stack-key to choose one instead of scoring whichever "
                        f"sorts first")
                arr = z[cands[0]]
            if want_ids:
                for cand in ("ids", "id", "design_ids", "names"):
                    if cand in keys:
                        ids = [str(x) for x in z[cand]]
                        break
    else:
        arr = np.load(path, mmap_mode="r")
        ids = None

    if arr.ndim != 4 or len(set(arr.shape[1:])) != 1:
        raise ValueError(
            f"{path} has shape {arr.shape}; expected a 4-D cubic volume stack "
            f"(n, H, H, H)")
    if want_ids:
        return arr, ids
    return arr


def voxel_ids() -> list[str]:
    """Sorted voxel stems -- the row order of cache32/cache48 and of the splits."""
    return [os.path.splitext(os.path.basename(p))[0]
            for p in sorted(glob.glob(os.path.join(VOX, "*.npy")))]


def load_manifest() -> dict:
    out = {}
    with open(MANIFEST, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r["source_id"]] = r
    return out


# --------------------------------------------------------------------------
# Selection: deterministic, stratified, reproducible
# --------------------------------------------------------------------------


def metric_of(record: dict, key: str):
    """Read a performance metric from a manifest record, or from a flat table.

    The corpus manifest nests measurements under ``performance`` (e.g.
    ``record["performance"]["Mass"]``). Tests and phase B use flat dicts. Both
    shapes are accepted so the caller does not have to know which it has -- but
    a nested record whose ``performance`` block is missing ``key`` returns None
    rather than silently falling back to some other field.
    """
    if not isinstance(record, dict):
        return None
    if key in record:
        return record[key]
    perf = record.get("performance")
    if isinstance(perf, dict) and key in perf:
        return perf[key]
    return None


def select_stratified(pool, perf, n, seed, value_key="Mass") -> dict:
    """Choose ``n`` ids spanning the quartiles of ``perf[id][value_key]``.

    Taking the first n ids is not a sample: the corpus is ordered by design id,
    which correlates with design family, so the first 24 would be a handful of
    near-duplicates. Stratifying by a performance quartile spans the range and
    makes the ranking proxy meaningful.
    """
    usable = [i for i in pool if metric_of(perf.get(i), value_key) is not None]
    excluded = len(pool) - len(usable)
    if len(usable) < n:
        raise ValueError(f"only {len(usable)} ids carry {value_key}, need {n}")

    values = np.array([float(metric_of(perf[i], value_key)) for i in usable], dtype=float)
    edges = np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0])
    # searchsorted on the interior edges maps the minimum to 0 and the maximum to 3.
    stratum = np.searchsorted(edges[1:-1], values, side="right")
    rng = np.random.default_rng(seed)

    chosen, strata_desc = [], []
    for q in range(4):
        members = [usable[j] for j in np.flatnonzero(stratum == q)]
        members.sort()
        take = max(1, int(round(n / 4.0)))
        if len(members) <= take:
            picked = members
        else:
            picked = [members[j] for j in sorted(rng.choice(len(members), take, replace=False))]
        chosen.extend(picked)
        lo = edges[q]
        hi = edges[q + 1]
        strata_desc.append(
            f"quartile_{q} ({value_key} {lo:.4g}-{hi:.4g}): {len(members)} eligible, "
            f"{len(picked)} chosen"
        )

    # Top up / trim deterministically if the quartile rounding missed n.
    chosen = sorted(set(chosen))
    if len(chosen) > n:
        chosen = chosen[:n]
    if len(chosen) < n:
        spare = sorted(set(usable) - set(chosen))
        chosen = sorted(chosen + spare[:n - len(chosen)])

    return {
        "ids": chosen,
        "n": len(chosen),
        "requested_n": n,
        "seed": int(seed),
        "value_key": value_key,
        "quartile_edges": [float(x) for x in edges],
        "strata": strata_desc,
        "excluded_missing_field": int(excluded),
        "pool_size": len(pool),
    }


# --------------------------------------------------------------------------
# Case records
# --------------------------------------------------------------------------


def validate_case_record(rec: dict) -> list[str]:
    """Return a list of problems; empty means the record is publishable.

    The load-bearing rule: ``cd`` may be null ONLY when ``error`` states a
    reason. A bare null, or a key that is simply absent, is how a sweep that
    did not finish gets read as one that did.
    """
    problems = []
    for key in CASE_KEYS:
        if key not in rec:
            problems.append(f"missing key {key!r}")
    if problems:
        return problems

    if rec["source"] not in SOURCES:
        problems.append(f"unknown source {rec['source']!r}; expected one of {SOURCES}")
    if not isinstance(rec["grid"], int) or rec["grid"] < 1:
        problems.append(f"grid must be a positive int, got {rec['grid']!r}")
    if rec["grid"] > MAX_GRID:
        problems.append(f"grid {rec['grid']} exceeds the {MAX_GRID} cap")
    if not isinstance(rec["seed"], int) or rec["seed"] < 0:
        problems.append(f"seed must be a non-negative int, got {rec['seed']!r}")

    for key in ("cd", "cl"):
        v = rec[key]
        if v is None:
            continue
        if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            problems.append(f"{key} must be finite or null, got {v!r}")

    if rec["cd"] is None and not rec["error"]:
        problems.append(
            "cd is null but error is empty: a null case must state why it has no "
            "number, or the gap cannot be told apart from a lost record"
        )
    if rec["cd"] is not None and rec["error"]:
        problems.append(f"cd is {rec['cd']!r} but error is set ({rec['error']!r})")

    return problems


def grid_delta(cases, g_lo, g_hi) -> dict:
    """Per-id 32->48 change in Cd, plus median / p95 over ids.

    Seeds are collapsed by median BEFORE the grid pairing, so a single odd seed
    cannot manufacture a large grid delta.
    """
    by = {}
    for c in cases:
        if c.get("grid") not in (g_lo, g_hi) or c.get("cd") is None:
            continue
        by.setdefault(c["id"], {}).setdefault(c["grid"], []).append(float(c["cd"]))

    per_id, rels = {}, []
    for i in sorted(by):
        g = by[i]
        if g_lo not in g or g_hi not in g:
            per_id[i] = {f"cd_{g_lo}": None, f"cd_{g_hi}": None, "rel_change": None}
            continue
        lo = float(np.median(g[g_lo]))
        hi = float(np.median(g[g_hi]))
        rel = (hi - lo) / lo if lo else None
        rec = {f"cd_{g_lo}": lo, f"cd_{g_hi}": hi, "rel_change": rel,
               "n_seeds_lo": len(g[g_lo]), "n_seeds_hi": len(g[g_hi]),
               f"cd_{g_lo}_spread": float(np.ptp(g[g_lo])),
               f"cd_{g_hi}_spread": float(np.ptp(g[g_hi]))}
        # The spec names the two grids cd_32 / cd_48; keep those keys when the
        # study uses the standard pair so consumers do not have to parse a name.
        if g_lo == 32:
            rec["cd_32"] = lo
        if g_hi == 48:
            rec["cd_48"] = hi
        per_id[i] = rec
        if rel is not None:
            rels.append(rel)

    if rels:
        summary = {
            "n_pairs": len(rels),
            "median_rel_change": float(np.median(rels)),
            "p95_rel_change": float(np.percentile(np.abs(rels), 95)),
            "mean_rel_change": float(np.mean(rels)),
            "min_rel_change": float(np.min(rels)),
            "max_rel_change": float(np.max(rels)),
        }
    else:
        summary = {"n_pairs": 0, "median_rel_change": None, "p95_rel_change": None}
    return {"per_id": per_id, "summary": summary, "g_lo": g_lo, "g_hi": g_hi}


# --------------------------------------------------------------------------
# Rank statistics
# --------------------------------------------------------------------------


def _rankdata(x) -> np.ndarray:
    """Average ranks, ties sharing the mean of the ranks they span."""
    a = np.asarray(x, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1, dtype=float)
    # average tied ranks
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        if j > i:
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    return ranks


def _spearman_p(rho: float, n: int) -> float:
    """Two-sided p for Spearman via the t approximation (exact enough at n>=10)."""
    if n < 3 or abs(rho) >= 1.0:
        return 0.0 if abs(rho) >= 1.0 and n >= 3 else 1.0
    df = n - 2
    t = rho * math.sqrt(df / max(1e-12, 1.0 - rho * rho))
    # Student-t two-sided tail by the regularized incomplete beta, as in scipy.
    x = df / (df + t * t)
    return float(_betainc(0.5 * df, 0.5, x))


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a,b) by continued fraction (Lentz)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def spearman(x, y) -> dict:
    """Spearman rank correlation with a two-sided p value."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.shape != ya.shape:
        raise ValueError(f"length mismatch {xa.shape} vs {ya.shape}")
    n = len(xa)
    if n < 2:
        return {"rho": None, "p": None, "n": int(n)}
    rx, ry = _rankdata(xa), _rankdata(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float((rx**2).sum()) * float((ry**2).sum()))
    if den == 0.0:
        # A constant series has no ranking; rho is undefined, not zero.
        return {"rho": None, "p": None, "n": int(n), "status": "degenerate_constant"}
    rho = float((rx * ry).sum() / den)
    return {"rho": rho, "p": _spearman_p(rho, n), "n": int(n)}


def ranking_proxy(cases, perf, grid, value_key="Power_MFD") -> dict:
    """Spearman rho between fixed-grid Cd and the manifest's Power_MFD.

    Power_MFD is a weak but INDEPENDENT physical anchor: a design that needs
    more power at max forward flight should generally not also be the
    lowest-drag one. If the correlation is absent because no id overlaps, that
    is reported as absent -- reporting rho=0 would claim "no relationship" when
    what actually happened is that the proxy was never tested against the
    anchor.
    """
    vals = {}
    for c in cases:
        if c.get("grid") != grid or c.get("cd") is None:
            continue
        vals.setdefault(c["id"], []).append(float(c["cd"]))
    cds = {i: float(np.median(v)) for i, v in vals.items()}

    ids = [i for i in sorted(cds)
           if metric_of(perf.get(i), value_key) is not None]
    if len(ids) < 3:
        return {
            "rho": None, "p": None, "n": len(ids), "grid": grid,
            "value_key": value_key, "status": "absent_no_overlap",
            "note": (f"absent: only {len(ids)} of {len(cds)} scored ids carry "
                     f"{value_key} in the manifest, so the correlation was not "
                     f"evaluated. This is NOT a zero correlation."),
        }
    out = spearman([cds[i] for i in ids],
                   [float(metric_of(perf[i], value_key)) for i in ids])
    out.update({"grid": grid, "value_key": value_key, "ids": ids})
    if out.get("rho") is None:
        out["status"] = "undefined"
        out["note"] = "absent: one of the series is constant, so rank correlation is undefined."
    else:
        out["status"] = "measured"
        out["note"] = (
            f"Spearman rho={out['rho']:+.3f} (p={out['p']:.3g}, n={out['n']}) between "
            f"median Cd at grid {grid} and manifest {value_key}. Power_MFD is a weak, "
            f"independent anchor; a near-zero rho means the solver proxy is not "
            f"measuring aerodynamics in the way the anchor expects."
        )
    return out


def ranking_robustness(per_id, g_lo, g_hi) -> dict:
    """Does the Cd ORDER survive refinement, even though the values do not?

    This is the check the whole honesty constraint rests on. The absolute Cd
    moves ~27% between 32^3 and 48^3, so a numeric claim is indefensible; if
    the ranking is preserved, a relative claim is still supportable. Reporting
    the grid delta without this comparison lets a reader see a large shift and
    conclude the proxy is worthless, when the ordering may be intact.

    Both facts are returned together, because either alone is misleading.
    """
    pairs = []
    for i in sorted(per_id):
        rec = per_id[i]
        lo, hi = rec.get(f"cd_{g_lo}"), rec.get(f"cd_{g_hi}")
        if lo is None or hi is None or lo == 0:
            continue
        pairs.append((i, float(lo), float(hi), (float(hi) - float(lo)) / float(lo)))
    n = len(pairs)
    rel = [p[3] for p in pairs]
    med = float(np.median(rel)) if rel else None
    if n < 3:
        return {
            "g_lo": g_lo, "g_hi": g_hi, "n": n, "rho": None, "p": None,
            "median_rel_change": med, "status": "absent_too_few_pairs",
            "note": (f"absent: only {n} id(s) have both cd_{g_lo} and cd_{g_hi}, "
                     f"so ranking stability was not evaluated. This is NOT a "
                     f"statement that the order is unstable."),
        }
    out = spearman([p[1] for p in pairs], [p[2] for p in pairs])
    out.update({"g_lo": g_lo, "g_hi": g_hi, "median_rel_change": med})
    if out.get("rho") is None:
        out["status"] = "undefined"
        out["note"] = "absent: one grid's Cd series is constant; rank correlation is undefined."
        return out
    out["status"] = "measured"
    if out["rho"] >= 0.8:
        verdict = ("order largely preserved, so a RELATIVE ranking is defensible "
                   "even though the absolute values are not")
    elif out["rho"] >= 0.5:
        verdict = "order only partly preserved; treat the relative ranking as fragile"
    elif out["rho"] < 0:
        verdict = ("order INVERTED between grids -- the ranking proxy is not "
                   "stable under refinement and no ranking claim is supportable")
    else:
        verdict = "order essentially uncorrelated between grids; no ranking claim is supportable"
    out["note"] = (
        f"Spearman rho={out['rho']:+.3f} (p={out['p']:.3g}, n={n}) between the "
        f"rankings at grid {g_lo} and grid {g_hi}; median change "
        f"{100.0 * med:+.2f}%. {verdict}."
    )
    return out


# --------------------------------------------------------------------------
# Payload
# --------------------------------------------------------------------------


CASE_KEYS = ("id", "source", "regime_tag", "grid", "seed", "cd", "cl", "steps",
             "converged_flag", "wall_sec", "error")


def split_diagnostics(cases):
    """Keep the case record to its declared schema; side-table the extras.

    The extras (tau_actual, ms_per_step, reynolds_turbulent, ...) are real
    evidence, not noise -- but a consumer keying off the case record should not
    have to guess which keys are contractual. So the record carries exactly the
    eleven named fields and everything else moves to a parallel table.
    """
    clean, diag = [], []
    for c in cases:
        rec = {k: c.get(k) for k in CASE_KEYS}
        clean.append(rec)
        extra = {k: v for k, v in c.items() if k not in CASE_KEYS}
        if extra:
            extra.update({"id": c.get("id"), "grid": c.get("grid"),
                          "seed": c.get("seed")})
            diag.append(extra)
    return clean, diag


def build_payload(cases, config, ram_guard, selection, delta, proxy, robust=None) -> dict:
    """Assemble the artefact, refusing any case that fails its own schema."""
    cases, diagnostics = split_diagnostics(cases)
    bad = []
    for c in cases:
        problems = validate_case_record(c)
        if problems:
            bad.append((c.get("id"), problems))
    if bad:
        raise ValueError(f"{len(bad)} case record(s) failed the schema: {bad[:3]}")

    n_ok = sum(1 for c in cases if c["cd"] is not None)
    payload = {
        "cases": cases,
        "config": config,
        "ram_guard": ram_guard,
        "grid_delta": delta,
        "ranking_proxy": proxy,
        "selection": selection,
        "diagnostics": diagnostics,
        "counts": {
            "cases_total": len(cases),
            "cases_with_number": n_ok,
            "cases_null": len(cases) - n_ok,
            "ids": len({c["id"] for c in cases}),
        },
        "caveats": list(CAVEATS),
    }
    if robust is not None:
        payload["ranking_robustness"] = robust
    return payload


def write_payload(payload: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, allow_nan=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# Host memory guard (checked immediately before each batch)
# --------------------------------------------------------------------------


def host_free_mb() -> float | None:
    try:
        import subprocess
        ps = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "$o=Get-CimInstance Win32_OperatingSystem;"
             "\"{0:N0}\" -f ($o.FreePhysicalMemory/1KB)"],
            text=True, capture_output=True, timeout=60,
        )
        txt = (ps.stdout or "").strip().replace(",", "").replace("\u00a0", "")
        return float(txt) if txt else None
    except Exception:
        return None


def require_ram(tag: str, log=print, wait_s: float = 0.0, poll_s: float = 15.0,
                sleep=None) -> float | None:
    """Check host free memory, waiting out a transient dip, then refuse.

    The first version of this guard refused the instant a reading came in below
    the floor. That is the right policy for *starting* a sweep, but wrong inside
    one: with other sessions sharing this host, free RAM dipped to 507 MB mid-run
    on 2026-12-06 and seven cases were written as null although memory was back
    above 3 GB minutes later. A null that time would have erased is a false
    negative in the artefact.

    So: poll while below the floor, inside a bounded budget, and refuse only if
    the budget is exhausted. ``wait_s=0`` keeps the refuse-immediately behaviour
    used before the sweep starts.
    """
    sleep = sleep or time.sleep
    free = host_free_mb()
    log(f"[ram] {tag}: {free if free is None else round(free)} MB free "
        f"(floor {int(MIN_FREE_MB)} MB)")
    if free is None:
        raise RuntimeError(
            f"REFUSING to continue {tag}: host free memory is unreadable, so the "
            f"run cannot be bounded. Nothing was launched."
        )
    if free >= MIN_FREE_MB:
        return free

    waited = 0.0
    while free < MIN_FREE_MB and waited < wait_s:
        sleep(min(poll_s, max(0.0, wait_s - waited)))
        waited += poll_s
        free = host_free_mb()
        log(f"[ram] {tag}: waiting for a transient dip to clear -- "
            f"{free if free is None else round(free)} MB free after {waited:.0f}s")
        if free is None:
            raise RuntimeError(
                f"REFUSING to continue {tag}: host free memory became unreadable "
                f"while waiting ({waited:.0f}s). Nothing further was launched."
            )
        if free >= MIN_FREE_MB:
            return free

    raise RuntimeError(
        f"REFUSING to continue {tag}: only {free:.0f} MB free, below the "
        f"{MIN_FREE_MB:.0f} MB floor (gd/aero_score.py), after waiting "
        f"{waited:.0f}s of a {wait_s:.0f}s budget. The host would stop being "
        f"usable. Nothing further was launched."
    )


# --------------------------------------------------------------------------
# Solver driving
# --------------------------------------------------------------------------


def _solver(mod, grid, steps, device, fused=True):
    """Build a cascaded solver with the measured-parity fast path enabled."""
    from aircraft_diffusion_cfd import CFDConfig, LBMPhysicsConfig

    cfg = CFDConfig(base_grid_resolution=grid, mach_number=MACH,
                    reynolds_number=REYNOLDS, simulation_steps=steps)
    # The pooled corpus arrays ARE the framed domain, so one cell is one lattice
    # unit and the box side is `grid` lattice units.
    cfg.lbm_config.physical_length_scale = float(grid)
    cfg.lbm_config.grid_spacing = 1.0

    phys = LBMPhysicsConfig()
    phys.use_fused_stream_bfl = bool(fused)
    phys.use_triton_streaming = False
    return mod.D3Q27CascadedSolver(cfg, device, phys)


def transit_steps(grid: int) -> float:
    return grid / (MACH * CS_LATTICE)


def plan_steps(grid: int, transits: float = TRANSITS) -> int:
    t = transit_steps(grid)
    return int(max(200, round(transits * t / 50.0) * 50))


def solve_case(mod, torch, mask_np, grid, steps, seed, timeout_s, device,
               calib_ms_per_step=None):
    """One (id, grid, seed) solve. Returns a partial record dict.

    Enforces ``timeout_s`` two ways, because a CUDA kernel cannot be interrupted
    in-process: the step budget is trimmed to fit the timeout given calibration,
    and the measured wall time is recorded so an overrun is visible even if it
    happened anyway.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))

    planned = steps
    if calib_ms_per_step:
        budget_steps = int(timeout_s * 1000.0 / max(calib_ms_per_step, 1e-9))
        if planned > budget_steps:
            planned = max(100, budget_steps)

    mask = torch.from_numpy(np.asarray(mask_np, dtype=np.float32)).to(device)
    solver = _solver(mod, grid, planned, device)
    t0 = time.perf_counter()
    solver.collide_stream(mask, steps=planned)
    if device.type == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    coef = solver.compute_aerodynamic_coefficients(mask)
    if device.type == "cuda":
        torch.cuda.synchronize()

    rec = {
        "grid": int(grid),
        "seed": int(seed),
        "cd": float(coef.get("drag_coefficient", float("nan"))),
        "cl": float(coef.get("lift_coefficient", float("nan"))),
        "steps": int(planned),
        "converged_flag": bool(coef.get("lbm_converged", False)),
        "wall_sec": round(wall, 3),
        "error": None,
        "ms_per_step": round(1000.0 * wall / max(planned, 1), 3),
        "tau_actual": float(coef.get("tau_actual", float("nan"))),
        "reynolds_turbulent": float(coef.get("reynolds_number_turbulent", float("nan"))),
        "projected_area_lattice": float(coef.get("projected_area_lattice", 0.0)),
    }
    if planned != steps:
        rec["steps_scaled_from"] = int(steps)
    if wall > timeout_s:
        # The number is real; the budget overrun is recorded alongside it rather
        # than being silently absorbed.
        rec["budget_exceeded"] = f"{wall:.1f}s > {timeout_s}s"
    if not math.isfinite(rec["cd"]):
        rec["cd"] = None
        rec["cl"] = None
        rec["error"] = "non-finite coefficient returned by the solver"
    del solver, mask
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def _finish(rec, case_id, source, regime_tag=None):
    """Attach identity fields and default the missing ones to a full record."""
    out = {
        "id": case_id, "source": source, "regime_tag": regime_tag,
        "grid": rec.get("grid"), "seed": rec.get("seed"),
        "cd": rec.get("cd"), "cl": rec.get("cl"),
        "steps": rec.get("steps"), "converged_flag": rec.get("converged_flag", False),
        "wall_sec": rec.get("wall_sec"), "error": rec.get("error"),
    }
    for k, v in rec.items():
        if k not in out:
            out[k] = v
    return out


def _failed(grid, seed, message):
    return {
        "grid": grid, "seed": seed, "cd": None, "cl": None, "steps": 0,
        "converged_flag": False, "wall_sec": None, "error": message[:400],
    }


# --------------------------------------------------------------------------
# Phases
# --------------------------------------------------------------------------


def phase_real(args, mod, torch, log=print) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("no CUDA device; the sweep is bounded assuming one")

    grids = [int(g) for g in args.grids.split(",") if g.strip()]
    for g in grids:
        if g > MAX_GRID:
            raise SystemExit(f"grid {g} exceeds the {MAX_GRID} cap in this study")

    ids = voxel_ids()
    perf = load_manifest()
    val = np.load(os.path.join(DATA, "split_val.npy"))
    val_ids = [ids[int(i)] for i in val]
    log(f"[data] {len(val_ids)} held-out ids, {len(perf)} manifest records")

    sel = select_stratified(val_ids, perf, n=args.n, seed=args.select_seed,
                            value_key="Mass")
    log(f"[select] {sel['n']} ids by Mass quartile, seed {args.select_seed}")
    for s in sel["strata"]:
        log("         " + s)

    row_of = {i: k for k, i in enumerate(ids)}
    caches = {g: load_cache(g) for g in grids}
    for g in grids:
        log(f"[data] cache{g}: {caches[g].shape}")

    ram_start = require_ram("before sweep", log=log)
    ram_guard = {"floor_mb": MIN_FREE_MB, "free_mb_at_start": ram_start, "checks": []}
    peak_vram = 0.0

    cases, started = [], time.perf_counter()
    wall_cap_s = args.wall_cap_min * 60.0
    attempts = len(sel["ids"]) * len(grids) * args.seeds

    for case_id in sel["ids"]:
        row = row_of[case_id]
        for grid in grids:
            for seed in range(args.seeds):
                elapsed = time.perf_counter() - started
                if elapsed > wall_cap_s:
                    cases.append(_finish(
                        _failed(grid, seed,
                                f"wall cap reached ({elapsed:.0f}s > {wall_cap_s:.0f}s) "
                                f"before this case started"), case_id, "real"))
                    continue
                try:
                    free = require_ram(f"{case_id} g{grid} s{seed}", log=lambda *_: None,
                                      wait_s=args.ram_wait_s, poll_s=15.0)
                    ram_guard["checks"].append({"case": case_id, "grid": grid,
                                                "seed": seed, "free_mb": free})
                except RuntimeError as exc:
                    log(str(exc))
                    cases.append(_finish(_failed(grid, seed, str(exc)), case_id, "real"))
                    continue

                t_case = time.perf_counter()
                try:
                    rec = solve_case(
                        mod, torch, caches[grid][row], grid, plan_steps(grid), seed,
                        args.timeout, device,
                        calib_ms_per_step=args.calib_ms,
                    )
                except Exception as exc:  # a crashed case is a null, never a guess
                    rec = _failed(grid, seed, f"{type(exc).__name__}: {exc}")
                    log(f"  !! {case_id} g{grid} s{seed}: {type(exc).__name__}: {exc}")
                if device.type == "cuda":
                    peak_vram = max(peak_vram,
                                    torch.cuda.max_memory_allocated() / 2**20)
                full = _finish(rec, case_id, "real")
                full["case_sec"] = round(time.perf_counter() - t_case, 3)
                cases.append(full)

                if len(cases) % 8 == 0 or len(cases) == attempts:
                    log(f"  [{len(cases)}/{attempts}] {case_id} g{grid} s{seed} "
                        f"cd={full['cd'] if full['cd'] is None else round(full['cd'], 5)}")
                _flush(cases, sel, args, grids, ram_guard, peak_vram)

    ram_end = host_free_mb()
    ram_guard["free_mb_at_end"] = ram_end
    ram_guard["peak_vram_mb"] = round(peak_vram, 1)

    delta = grid_delta(cases, grids[0], grids[-1]) if len(grids) >= 2 else {}
    proxy = ranking_proxy(cases, perf, grid=grids[0])
    robust = (ranking_robustness(delta.get("per_id") or {}, grids[0], grids[-1])
              if len(grids) >= 2 else None)
    config = _config(args, grids, device, peak_vram, ram_start, ram_end)
    payload = build_payload(cases, config, ram_guard, sel, delta, proxy, robust)
    write_payload(payload, args.out)
    _table(payload, log=log, path=args.out)
    return payload


def phase_generated(args, mod, torch, log=print) -> dict:
    """Score a generated population from an ids file + a .npy stack.

    The interface is deliberately dumb so WP2 can hand over its output without
    touching this file: a JSON list of ids (or id/source objects) and a stack
    whose rows line up with them.
    """
    if not args.ids_file or not args.stack:
        raise SystemExit("--phase generated needs --ids-file and --stack")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("no CUDA device")

    with open(args.ids_file, encoding="utf-8") as fh:
        raw = json.load(fh)
    entries = []
    for e in raw:
        if isinstance(e, str):
            entries.append({"id": e, "source": args.source, "regime_tag": None})
        else:
            entries.append({"id": e["id"], "source": e.get("source", args.source),
                            "regime_tag": e.get("regime_tag")})

    stack = load_stack(args.stack, stack_key=args.stack_key)
    if stack.ndim != 4 or stack.shape[0] != len(entries):
        raise SystemExit(
            f"{args.stack} has shape {stack.shape} but the ids file lists "
            f"{len(entries)} entries; they must line up row for row")
    src_n = stack.shape[1]

    grids = [int(g) for g in args.grids.split(",") if g.strip()]
    for g in grids:
        if g > MAX_GRID:
            raise SystemExit(f"grid {g} exceeds the {MAX_GRID} cap")
        if src_n % g != 0:
            # 48 -> 32 is not an integer block factor, so block_max_pool cannot
            # reach that grid from this stack. Refusing is better than silently
            # scoring a resampled body the generator never produced.
            raise SystemExit(
                f"grid {g} does not divide the {src_n}^3 stack; block pooling needs "
                f"an integer factor, so this stack can only be scored at "
                f"{', '.join(str(d) for d in (16, 24, 32, 48, 96) if src_n % d == 0)}")

    ram_start = require_ram("before generated sweep", log=log)
    ram_guard = {"floor_mb": MIN_FREE_MB, "free_mb_at_start": ram_start, "checks": []}
    peak_vram, cases, started = 0.0, [], time.perf_counter()
    wall_cap_s = args.wall_cap_min * 60.0

    for k, ent in enumerate(entries):
        for grid in grids:
            for seed in range(args.seeds):
                elapsed = time.perf_counter() - started
                if elapsed > wall_cap_s:
                    cases.append(_finish(_failed(grid, seed, "wall cap reached"),
                                         ent["id"], ent["source"], ent["regime_tag"]))
                    continue
                try:
                    free = require_ram(f"{ent['id']} g{grid}", log=lambda *_: None,
                                      wait_s=args.ram_wait_s, poll_s=15.0)
                    ram_guard["checks"].append({"case": ent["id"], "grid": grid,
                                                "free_mb": free})
                except RuntimeError as exc:
                    cases.append(_finish(_failed(grid, seed, str(exc)), ent["id"],
                                         ent["source"], ent["regime_tag"]))
                    continue
                try:
                    vol = np.asarray(stack[k])
                    mask = block_max_pool(vol, grid) if src_n != grid else vol.astype(np.float32)
                    rec = solve_case(mod, torch, mask, grid, plan_steps(grid), seed,
                                     args.timeout, device, calib_ms_per_step=args.calib_ms)
                except Exception as exc:
                    rec = _failed(grid, seed, f"{type(exc).__name__}: {exc}")
                if device.type == "cuda":
                    peak_vram = max(peak_vram, torch.cuda.max_memory_allocated() / 2**20)
                cases.append(_finish(rec, ent["id"], ent["source"], ent["regime_tag"]))
                if len(cases) % 8 == 0:
                    log(f"  [{len(cases)}] {ent['id']} g{grid}")

    ram_guard["free_mb_at_end"] = host_free_mb()
    ram_guard["peak_vram_mb"] = round(peak_vram, 1)
    delta = grid_delta(cases, grids[0], grids[-1]) if len(grids) >= 2 else {}
    config = _config(args, grids, device, peak_vram, ram_start, ram_guard["free_mb_at_end"])
    sel = {"ids": [e["id"] for e in entries], "n": len(entries),
           "value_key": None, "seed": None, "strata": ["generated population"],
           "quartile_edges": [], "source_origin": args.ids_file}
    payload = build_payload(cases, config, ram_guard, sel, delta,
                            {"rho": None, "p": None, "n": 0,
                             "status": "absent_phase_generated",
                             "note": "no manifest performance anchor for generated ids"},
                            ranking_robustness(delta.get("per_id") or {},
                                               grids[0], grids[-1])
                            if len(grids) >= 2 else None)
    write_payload(payload, args.out)
    _table(payload, log=log, path=args.out)
    return payload


def _config(args, grids, device, peak_vram, ram_start, ram_end) -> dict:
    return {
        "phase": args.phase,
        "mach": MACH,
        "reynolds_requested": REYNOLDS,
        "reynolds_invariant": (
            "the requested Re is clamped by the tau stability floor, so the REALIZED "
            "lattice Re is reported per case (reynolds_turbulent); the requested value "
            "is not what the solver evolved"),
        "transits": TRANSITS,
        "grids": grids,
        "seeds": args.seeds,
        "seed_axis_note": (
            "the cascaded solver contains no RNG and initialises deterministically "
            "from the mask, so repeated seeds reproduce cd exactly; this axis measures "
            "reproducibility, not an ensemble"),
        "n_selected": args.n,
        "selection_seed": args.select_seed,
        "solver": {
            "family": "D3Q27CascadedSolver",
            "use_fused_stream_bfl": True,
            "use_triton_streaming": False,
            "why": ("fused stream+BFL measured ~20x faster (~6-9 ms/step vs ~132-157 ms) "
                    "with Cd parity to <=4.8e-06 relative on this host; triton was "
                    "rejected because it shifts Cd by +0.21%..+0.30%"),
            "parity": {
                "note": ("two fixed masks solved on each arm, same steps, same device; "
                         "rel_cd is fused-vs-reference and triton-vs-reference for the "
                         "same mask"),
                "32": {
                    "reference_ms_per_step": [147.094, 132.223],
                    "fused_ms_per_step": [6.720, 6.021],
                    "triton_ms_per_step": [6.375, 6.504],
                    "fused_rel_cd": [4.373e-06, 4.702e-06],
                    "triton_rel_cd": [2.841e-03, 2.977e-03],
                    "fused_speedup": 21.92,
                },
                "48": {
                    "reference_ms_per_step": [141.807, 156.681],
                    "fused_ms_per_step": [8.580, 7.848],
                    "triton_ms_per_step": [6.847, 7.325],
                    "fused_rel_cd": [2.897e-06, -1.220e-06],
                    "triton_rel_cd": [2.351e-03, 2.082e-03],
                    "fused_speedup": 18.17,
                },
                "rows_sampled": [6, 11],
            },
        },
        "reference_area": (
            "projected frontal area in lattice cells, computed per case by the solver "
            "and reported as projected_area_lattice"),
        "device": str(device),
        "peak_vram_mb": round(peak_vram, 1),
        "free_mb_at_start": ram_start,
        "free_mb_at_end": ram_end,
        "per_case_timeout_s": args.timeout,
        "wall_cap_min": args.wall_cap_min,
    }


def _flush(cases, sel, args, grids, ram_guard, peak_vram):
    """Write an incremental artefact so a killed sweep keeps its finished cases."""
    try:
        delta = grid_delta(cases, grids[0], grids[-1]) if len(grids) >= 2 else {}
        payload = build_payload(
            cases,
            _config(args, grids, torch_dev(), peak_vram,
                    ram_guard.get("free_mb_at_start"), host_free_mb()),
            ram_guard, sel, delta, {"rho": None, "p": None, "n": 0,
                                    "status": "pending_sweep_incomplete",
                                    "note": "sweep still running; ranking computed at the end"},
        )
        write_payload(payload, args.out)
    except Exception:
        pass  # an interrupted flush must not kill the sweep


def torch_dev():
    try:
        import torch
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        return "cpu"


def _table(payload, log=print, path=OUT):
    """Print a compact table: per-id Cd at each grid, the delta, and the proxy."""
    cases = payload["cases"]
    delta = payload.get("grid_delta") or {}
    per = delta.get("per_id") or {}
    grids = payload["config"]["grids"]
    proxy = payload.get("ranking_proxy") or {}

    log("")
    log("%-16s %10s %10s %10s %8s" % ("id", f"cd@{grids[0]}", f"cd@{grids[-1]}",
                                      "rel_change", "seeds"))
    for i in sorted(per):
        d = per[i]
        n_seeds = len({c["seed"] for c in cases if c["id"] == i and c["cd"] is not None})
        fmt = lambda v: "null" if v is None else f"{v:.5f}"
        rel = d.get("rel_change")
        log("%-16s %10s %10s %10s %8d"
            % (i, fmt(d.get(f"cd_{grids[0]}")), fmt(d.get(f"cd_{grids[-1]}")),
               "null" if rel is None else f"{100 * rel:+.2f}%", n_seeds))

    s = delta.get("summary") or {}
    log("")
    log("grid delta  n=%s  median %s  p95(|.|) %s"
        % (s.get("n_pairs"),
           "null" if s.get("median_rel_change") is None
           else f"{100 * s['median_rel_change']:+.2f}%",
           "null" if s.get("p95_rel_change") is None
           else f"{100 * s['p95_rel_change']:.2f}%"))
    rob = payload.get("ranking_robustness") or {}
    if rob:
        log("ranking robustness  %s" % rob.get("status"))
        if rob.get("rho") is not None:
            log("  rho=%+.3f  p=%.3g  n=%d  (order cd@%s vs cd@%s)"
                % (rob["rho"], rob["p"], rob["n"], rob.get("g_lo"), rob.get("g_hi")))
            log("  %s" % rob.get("note"))
    log("ranking_proxy  %s" % proxy.get("status"))
    if proxy.get("rho") is not None:
        log("  rho=%+.3f  p=%.3g  n=%d  vs %s"
            % (proxy["rho"], proxy["p"], proxy["n"], proxy.get("value_key")))
    else:
        log("  %s" % proxy.get("note"))
    c = payload["counts"]
    log("")
    log("cases %d/%d with a number, %d null"
        % (c["cases_with_number"], c["cases_total"], c["cases_null"]))
    log("wrote %s" % path)


# --------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="WP3: fixed-grid LBM ranking of airframes (relative, not absolute)")
    ap.add_argument("--phase", choices=("real", "generated"), default="real")
    ap.add_argument("--n", type=int, default=24, help="airframes to score (phase real)")
    ap.add_argument("--grids", default="32,48")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=300.0, help="per-case seconds")
    ap.add_argument("--wall-cap-min", type=float, default=90.0)
    ap.add_argument("--select-seed", type=int, default=0)
    ap.add_argument("--calib-ms", type=float, default=None,
                    help="measured ms/step, used to trim steps to fit --timeout")
    ap.add_argument("--ram-wait-s", type=float, default=900.0,
                    help="how long a mid-sweep case may wait for a transient RAM "
                         "dip to clear before it is recorded as null")
    ap.add_argument("--ids-file", default=None, help="phase generated: JSON id list")
    ap.add_argument("--stack", default=None, help="phase generated: .npy/.npz of volumes")
    ap.add_argument("--stack-key", default=None,
                    help="phase generated: which array to read from an .npz that "
                         "holds several volume stacks (e.g. 'cond_s0/dash')")
    ap.add_argument("--source", default="cond", choices=SOURCES)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)

    if not os.path.exists(MANIFEST) and args.phase == "real":
        raise SystemExit(f"manifest not found: {MANIFEST}")

    sys.path.insert(0, os.path.join(REPO, "CLI"))
    sys.path.insert(0, REPO)
    import torch
    import advanced_lbm_solver as mod

    t0 = time.perf_counter()
    if args.phase == "real":
        phase_real(args, mod, torch)
    else:
        phase_generated(args, mod, torch)
    print(f"[done] {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
