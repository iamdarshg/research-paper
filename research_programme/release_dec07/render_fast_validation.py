"""Render generated samples next to real ones, as images. This is the final validation.

Called on the fast prior's checkpoint. Writes:
  fastrun/validation-grid.png  - rows: generated per regime, then real validation shapes

Judging is by looking at the image, with the descriptor numbers printed alongside as
corroboration, not as a substitute.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PILOT = HERE / 'pilot_epoch3000_v2'
RETRAIN = PILOT / 'retrain'
OUT = HERE / 'fastrun'

sys.path.insert(0, str(HERE))
import fast_prior as fp


def load_vae():
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('_v_ldm', frozen['model']['frozen_copy'])
    ldm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ldm)
    vc = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vc['ch'], base=vc['base'], down=8, hi=vc.get('hi', 8))
    vae.load_state_dict(vc['sd'], strict=True)
    vae.eval()
    with np.load(frozen['normalization']['frozen_copy']) as z:
        return vae, z['mu'].astype(np.float32), z['sd'].astype(np.float32), z['val_raw'][:6]


def projections(vox, scale=6):
    return [np.kron(vox.any(axis=ax).astype(np.uint8), np.ones((scale, scale), np.uint8)) * 230 for ax in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--w', type=float, default=4.0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[9001, 9002, 9003])
    ap.add_argument('--out', default='validation-grid.png')
    ap.add_argument('--run', default='fastrun', help='run directory holding fast_prior.pt')
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # The trainer rewrites this file every epoch, so a direct load can catch a
    # half-written archive. Retry on a stable copy instead of failing or re-running.
    import io
    import time
    global OUT
    OUT = HERE / args.run
    ck_path = OUT / 'fast_prior.pt'
    last = None
    for _ in range(20):
        try:
            ck = torch.load(io.BytesIO(ck_path.read_bytes()), map_location='cpu', weights_only=False)
            break
        except Exception as exc:  # noqa: BLE001 - only the race is retried
            last = exc
            time.sleep(1.0)
    else:
        raise SystemExit(f'could not read a stable checkpoint: {last}')
    model = fp.Diffusion(steps=500, ch=96, cond_dim=5, emb=256, lat=6)
    model.load_state_dict(ck['sd'])
    model.to(dev).eval()
    vae, mu, sd, real_raw = load_vae()
    mu_t = torch.from_numpy(mu)
    sd_t = torch.from_numpy(sd)
    conds = json.loads((PILOT / 'inference-inputs.json').read_text(encoding='utf-8'))['conditions']

    rows, labels = [], []
    for regime, vec in conds.items():
        tiles = []
        for seed in args.seeds:
            z = model.sample(1, torch.from_numpy(np.array(vec, dtype=np.float32))[None], device=dev,
                             w=args.w, generator=torch.Generator(device=dev).manual_seed(seed), n_steps=20)
            vox = (vae.dec(z.cpu() * sd_t + mu_t)[0, 0] > 0).numpy().astype(np.uint8)
            tiles += projections(vox)
        rows.append(np.hstack(tiles))
        labels.append(regime)
    for raw in real_raw:
        logits = vae.dec(torch.from_numpy(raw[None]))
        vox = (logits[0, 0] > 0).numpy().astype(np.uint8)
        rows.append(np.hstack(projections(vox)))
        labels.append('REAL')

    width = max(r.shape[1] for r in rows)
    pad = 10
    canvas = np.vstack([np.pad(r, ((0, pad), (0, width - r.shape[1])), constant_values=255) for r in rows])
    img = Image.fromarray(255 - canvas).convert('RGB')
    img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
    img.save(OUT / args.out)
    print(json.dumps({'saved': str(OUT / args.out), 'rows': labels,
                      'epochs': ck['epoch'], 'w': args.w}, indent=1))


if __name__ == '__main__':
    main()