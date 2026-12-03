"""Held-out threshold re-selection for the matched-occupancy control.

The matched-occupancy table picks, per arm, the logit threshold at which that arm's occupancy
equals the corpus occupancy, and then reads connectivity at that same threshold on the same
samples. That is in-sample selection, and the disclosed direction of the bias is favourable to
us: a threshold tuned on the evaluation set can only look as good as the tuning allows.

The earlier artefact recorded this as *not possible to measure* because `populations_s0.npz`
stores binary volumes already thresholded at logit > 0, while the sweep is over logits. But the
checkpoints and the split are both on disk, so the logits can be recomputed. This script does
that and converts the disclosure into a number.

WHAT A FRESH CLONE CAN AND CANNOT DO
------------------------------------
The checkpoints are on disk but NOT in version control: `runs/` is excluded by .gitignore
(30 directories, 60 .pt files, 133.2 MB). The split arrays and the held-out corpus cache ARE
committed, so a clone has the data but not the weights. Running this script therefore requires
first retraining the arms with `gd/stage_a.py` at the same (width, seed) cells, which takes
hours; the committed `data/thr_heldout.json` is the measurement that was made, not something a
clone can re-derive without that training. `data/checkpoint_manifest.json` (written by
`gd/ship_manifests.py`) records each checkpoint file and its SHA-256, so a reader
can at least tell WHICH weights were measured -- a digest identifies the inputs, it is not proof
that they produced the numbers and it does not substitute for having them.

  select the threshold on one half of the held-out set, read connectivity on the other half,
  in both directions, and compare with selecting and reading on the same half.

If the held-out deficit is close to the in-sample deficit, the threshold-optimism objection is
quantitatively small and we can say so with a measurement instead of a caveat.

Writes data/thr_heldout.json.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd import stage_a  # noqa: E402
from gd.robust import VAE, census, logits_gen, logits_recon, refit  # noqa: E402
from gd.splits import load_split  # noqa: E402

DATA = os.path.join(PROG, "data")
POSTERIOR_SEED = 20261128
CORPUS_OCC = 0.02997542288329197  # measured on the 32^3 held-out corpus


def corpus_occ_from(Xva: np.ndarray) -> float:
    """Occupancy of the held-out corpus, measured rather than assumed."""
    return float(Xva.reshape(len(Xva), -1).mean())


def ncomp_frac(logits: np.ndarray, thr: float) -> tuple:
    c = census(logits, thr)
    return float(c["frac_single"]), float(c["occ_mean"])


def pick_threshold(logits: np.ndarray, target_occ: float, grid: np.ndarray) -> float:
    occ = np.array([float((logits > t).mean()) for t in grid])
    return float(grid[int(np.argmin(np.abs(occ - target_occ)))])


def main():
    ap_args = None
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--widths", nargs="*", type=int, default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nsamp", type=int, default=128)
    ap.add_argument("--out", default="thr_heldout.json")
    args = ap.parse_args()
    ap_args = args

    device = "cuda" if torch.cuda.is_available() else "cpu"
    X = np.asarray(np.load(os.path.join(DATA, f"cache{args.res}.npy"), mmap_mode="r"))
    if X.ndim == 5:
        X = X[:, 0]
    X = np.asarray(X, dtype=np.uint8)
    tr = load_split("train", args.res)
    va = load_split("val", args.res)
    Xtr, Xva = X[tr], X[va]
    occ_target = corpus_occ_from(Xva)
    print(f"held-out corpus occupancy {occ_target:.6f} (n={len(Xva)})", flush=True)

    # deterministic halves of the held-out set
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(Xva))
    halfA, halfB = np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])

    grid = np.round(np.arange(-2.0, 2.001, 0.05), 2)

    rows = []
    for k in args.widths:
        tag = f"res{args.res}_k{k}_s{args.seed}"
        vp = os.path.join(PROG, "runs", tag, "vae.pt")
        if not os.path.exists(vp):
            print(f"  skip {tag}: no checkpoint", flush=True)
            continue
        ck = torch.load(vp, map_location="cpu", weights_only=False)
        model = VAE(res=args.res, base=int(ck.get("base", 12)), latent=k).to(device)
        model.load_state_dict(ck["sd"])
        model.eval()
        m, U, sigma, gs, Ztr, lam = refit(model, Xtr, device)

        # reconstruction logits on the whole held-out set, then split
        Lr = logits_recon(model, Xva, device)
        if Lr.ndim == 5:
            Lr = Lr[:, 0]
        # oracle logits: fixed posterior, one sample per held-out shape
        sig_c = torch.clamp(sigma, min=1e-4 * float(sigma[0]))
        g = torch.Generator(device="cpu"); g.manual_seed(POSTERIOR_SEED + k)
        eps = torch.randn((len(Xva), k), generator=g)
        Zg = (m.cpu() + (eps * sig_c.cpu()) @ U.cpu().T).numpy()
        Lg = logits_gen(model, Zg, device)
        if Lg.ndim == 5:
            Lg = Lg[:, 0]

        rec = {"k": k, "seed": args.seed, "tag": tag}
        for arm, L in (("recon", Lr), ("gauss", Lg)):
            LA, LB = L[halfA], L[halfB]
            Lfull = L
            # in-sample: select and read on the same samples
            tA = pick_threshold(LA, occ_target, grid)
            tB = pick_threshold(LB, occ_target, grid)
            tF = pick_threshold(Lfull, occ_target, grid)
            fA_in, oA = ncomp_frac(LA, tA)
            fB_in, oB = ncomp_frac(LB, tB)
            fF_in, oF = ncomp_frac(Lfull, tF)
            # held-out: select on one half, read on the other
            fA_ho, oA_ho = ncomp_frac(LA, tB)   # threshold from B applied to A
            fB_ho, oB_ho = ncomp_frac(LB, tA)   # threshold from A applied to B
            in_sample = 0.5 * (fA_in + fB_in)
            held_out = 0.5 * (fA_ho + fB_ho)
            rec[arm] = dict(
                thr_full=tF, occ_full=oF, frac_single_full=fF_in,
                in_sample=in_sample, held_out=held_out,
                optimism=in_sample - held_out,
                halves=dict(
                    A=dict(n=int(len(halfA)), thr_sel=tA, occ_sel=oA,
                           frac_single_in=fA_in, frac_single_ho=fA_ho, occ_ho=oA_ho),
                    B=dict(n=int(len(halfB)), thr_sel=tB, occ_sel=oB,
                           frac_single_in=fB_in, frac_single_ho=fB_ho, occ_ho=oB_ho),
                ),
            )
            print(f"  k={k:>2} {arm:<5} in-sample {in_sample:.3f}  held-out {held_out:.3f}  "
                  f"optimism {in_sample - held_out:+.3f}", flush=True)
        rows.append(rec)

    def agg(arm, field):
        v = [r[arm][field] for r in rows if arm in r]
        return dict(n=len(v), mean=float(np.mean(v)), min=float(np.min(v)),
                    max=float(np.max(v)), values=v) if v else None

    out = dict(res=args.res, seed=args.seed, nsamp=args.nsamp,
               corpus_occ=occ_target, grid=list(map(float, grid)),
               n_half=int(len(halfA)), rows=rows,
               summary={arm: {f: agg(arm, f) for f in
                              ("in_sample", "held_out", "optimism", "frac_single_full")}
                        for arm in ("recon", "gauss")})
    with open(os.path.join(DATA, args.out), "w") as f:
        json.dump(out, f, indent=1)
    print("\n=== summary over widths ===")
    for arm in ("recon", "gauss"):
        s = out["summary"][arm]
        if not s["in_sample"]:
            continue
        print(f"{arm:<5} in-sample mean {s['in_sample']['mean']:.3f} "
              f"({s['in_sample']['min']:.3f}-{s['in_sample']['max']:.3f})  "
              f"held-out mean {s['held_out']['mean']:.3f} "
              f"({s['held_out']['min']:.3f}-{s['held_out']['max']:.3f})  "
              f"optimism mean {s['optimism']['mean']:+.3f} "
              f"max {s['optimism']['max']:+.3f}")
    print(f"\nwrote data/{args.out}")


if __name__ == "__main__":
    main()