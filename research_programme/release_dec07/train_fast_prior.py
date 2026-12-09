"""Train the fast prior. Speed is measured and printed every epoch, not claimed.

Uses the pretrained 48^3 VAE only as a decoder (frozen). Denoises 96 x 6^3 latents.
Stops on --max-minutes and always leaves a resumable checkpoint.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE / 'pilot_epoch3000_v2'
RETRAIN = PILOT / 'retrain'
OUT = HERE / 'fastrun'  # overridden by --out
MIB = 1024 * 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20000)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--max-minutes', type=float, default=30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--unconditional', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--limit', type=int, default=0, help='debug: train on only N samples')
    ap.add_argument('--augment', action='store_true', help='dihedral augmentation (measured harmful here)')
    ap.add_argument('--conn-weight', type=float, default=0.0, dest='conn_weight')
    ap.add_argument('--arm-labels', default=None, help='npy of per-shape arm counts; enables arm conditioning')
    ap.add_argument('--cond_rows', default=str(HERE / 'fastrun' / 'cond_rows.npy'))
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = HERE / args.out

    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    if dev == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.9)
    OUT.mkdir(exist_ok=True)

    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    with np.load(frozen['normalization']['frozen_copy']) as z:
        train = z['train'].astype(np.float32)
        mu, sd = z['mu'].astype(np.float32), z['sd'].astype(np.float32)
    targets = json.loads(Path(frozen['targets']['frozen_copy']).read_text(encoding='utf-8'))
    # Conditioning = the per-row surrogate predictions the original trainer used
    # (build_conditioning). Regenerating them requires the live corpus + manifest +
    # voxel cache, so they are produced once by build_cond_rows.py and cached here.
    if args.arm_labels:
        # Arm count is a PROPERTY OF THE TARGET (dominant rotational harmonic of the
        # planform), so it is a legitimate conditioning variable, unlike the weak
        # surrogate-predicted performance vector used before.
        lab = np.load(args.arm_labels).astype(np.int64)
        if len(lab) != len(train):
            raise SystemExit(f'arm labels {len(lab)} != latents {len(train)}')
        vals = sorted(set(int(v) for v in lab))
        lookup = {v: i for i, v in enumerate(vals)}
        onehot = np.zeros((len(lab), len(vals)), dtype=np.float32)
        onehot[np.arange(len(lab)), [lookup[int(v)] for v in lab]] = 1.0
        cond = onehot
        (OUT / 'arm-classes.json').write_text(json.dumps({'classes': vals}, indent=2))
        print(f'arm conditioning on {len(vals)} classes {vals}', flush=True)
    else:
        cond_path = Path(args.cond_rows)
        if not cond_path.exists():
            raise SystemExit(f'{cond_path} missing: run build_cond_rows.py first')
        cond = np.load(cond_path).astype(np.float32)
        if cond.shape != (len(train), 5):
            raise SystemExit(f'cond rows {cond.shape} do not match latents ({len(train)}, 5)')

    import fast_prior as fp
    cond_dim = int(cond.shape[1])
    model = fp.Diffusion(steps=500, ch=96, cond_dim=cond_dim, emb=256, lat=6).to(dev)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Measured regression at 71 -> 241 epochs: shapes collapsed into blobs while the
    # loss kept falling. A flat 3e-4 from step 0 on a zero-init residual head is too
    # hot; use a short warmup then cosine decay to a small floor.
    steps_per_epoch = max(1, (len(train) + args.bs - 1) // args.bs)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(0.02 * total_steps))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        schedulers=[torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.02, total_iters=warmup),
                    torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps - warmup, 1),
                                                               eta_min=args.lr * 0.01)],
        milestones=[warmup])
    ck_path = OUT / 'fast_prior.pt'
    start = 0
    hist = []
    if ck_path.exists() and getattr(args, 'resume', False):
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['sd'])
        opt.load_state_dict(ck['opt'])
        start = int(ck['epoch'])
        hist = list(ck.get('history', []))
        print(f'resumed at epoch {start}', flush=True)

    if args.limit:
        train = train[:args.limit]
        cond = cond[:args.limit]
    Z = torch.from_numpy(train)
    C = torch.from_numpy(cond)
    n = len(Z)
    deadline = time.time() + args.max_minutes * 60
    # Measured: bf16 autocast makes 3x3x3 Conv3d 168x SLOWER on this Ada card
    # (387 ms vs 2.3 ms fwd+bwd at bs=64) due to a cuDNN kernel fallback. fp32 only.
    use_amp = False
    for ep in range(start, args.epochs):
        if time.time() > deadline:
            break
        model.train()
        t0 = time.time()
        perm = torch.randperm(n)
        run, nb = 0.0, 0
        for i in range(0, n, args.bs):
            if time.time() > deadline:
                break
            sel = perm[i:i + args.bs]
            z0 = Z[sel].to(dev, non_blocking=True)
            c = C[sel].to(dev, non_blocking=True)
            # Augmentation is DISABLED (measured): with dihedral flips in the loop the
            # tiny-subset loss plateaus at 0.72 while the identical run without it
            # reaches 0.40 and keeps falling. The corpus latents are near-isotropic
            # (corr(z0, rot90(z0)) = 0.09), so mirroring does not produce another valid
            # member of the distribution; it manufactures targets the model cannot fit.
            if args.augment:
                for ax in (2, 3, 4):
                    if torch.rand(()) < 0.5:
                        z0 = torch.flip(z0, dims=[ax])
                k = int(torch.randint(0, 4, ()))
                if k:
                    z0 = torch.rot90(z0, k, dims=(2, 3))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                loss = model.loss(z0, c, p_drop=0.0 if args.unconditional else 0.15,
                                  unconditional=args.unconditional,
                                  conn_weight=args.conn_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += float(loss.detach())
            nb += 1
        dt = time.time() - t0
        hist.append({'epoch': ep + 1, 'loss': run / max(nb, 1), 'sec': round(dt, 2)})
        print(f'epoch {ep+1} loss {hist[-1]["loss"]:.5f} {dt:.2f}s ({1.0/dt:.2f} ep/s)', flush=True)
        torch.save({'sd': model.state_dict(), 'opt': opt.state_dict(), 'epoch': ep + 1,
                    'n_params': npar, 'history': hist}, ck_path)

    status = {'finished': time.strftime('%Y-%m-%dT%H:%M:%S'), 'epochs': hist[-1]['epoch'] if hist else 0,
              'n_params': npar, 'device': dev, 'unconditional': bool(args.unconditional), 'amp': use_amp,
              'last_sec_per_epoch': hist[-1]['sec'] if hist else None}
    (OUT / f"train-status-{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status))


if __name__ == '__main__':
    main()