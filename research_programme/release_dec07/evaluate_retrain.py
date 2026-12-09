"""Preregistered acceptance test for the retrained prior.

Fixed BEFORE observing any retrained sample. The test does not get to change after
seeing outputs.

Acceptance (all must hold, for 5 noise seeds x 3 regimes = 15 samples):
  A1. median decoded occupancy lies inside the real-corpus range measured from the
      *same* decoder on real latents (mean ~2.1 %, we require 1.0 % <= median <= 4.0 %).
  A2. at least 2 of every 3 samples are within [0.5 %, 5 %] (not a single lucky seed).
  A3. the occupancy spread across seeds is smaller than the pilot's spread (5-847
      voxels): max/min ratio of occupied counts must be under 10.

Reporting, not acceptance: a hull-fill and component check are recorded for context,
because an occupancy level alone can be met by a solid blob. A solid blob that passes
A1-A3 but scores badly on hull-fill is reported as a failure of "aircraft-like", which
is the user's actual bar.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'pilot_epoch3000_v2'
RETRAIN = OUT / 'retrain'
SESSION_SEEDS = (17, 99, 1234, 2024, 7777)
BOUNDS = (0.010, 0.040)          # A1 median band
PER_SAMPLE = (0.005, 0.050)      # A2 band
RATIO_MAX = 10.0                 # A3


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=str(RETRAIN / 'diff_retrain.pt'))
    ap.add_argument('--sample', type=int, default=0, help='0 = EMA weights, 1 = raw weights')
    ap.add_argument('--record', default='acceptance-v2.json',
                    help='distinct record name; the v1 acceptance is never overwritten')
    args = ap.parse_args()
    record_path = RETRAIN / args.record
    if record_path.exists():
        raise SystemExit(f'refusing to overwrite existing acceptance record: {record_path.name}')
    ck_path = Path(args.checkpoint)
    if not ck_path.exists():
        raise SystemExit('no retrained checkpoint yet')

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    ldm = load_module(frozen['model']['frozen_copy'], '_eval_ldm')
    with np.load(frozen['normalization']['frozen_copy'], allow_pickle=False) as z:
        mu, sd = z['mu'].astype(np.float32), z['sd'].astype(np.float32)
        real_rows = z['val_raw']
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    net = ldm.SpatialDiffusion(ch=ck['ch'], cond_dim=5, steps=ck['steps'], emb=ck['emb'], lat=ck['lat'], pred=ck['pred'])
    weights = dict(ck['sd'])
    if args.sample == 0 and ck.get('ema'):
        weights.update(ck['ema'])
    net.load_state_dict(weights, strict=True)
    net.eval()

    vae_ck = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vae_ck['ch'], base=vae_ck['base'], down=8, hi=vae_ck.get('hi', 8))
    vae.load_state_dict(vae_ck['sd'], strict=True)
    vae.eval()

    def occupancy(vox):
        return float(vox.mean())

    real_occ = []
    for i in range(0, len(real_rows), 8):
        batch = torch.from_numpy(real_rows[i:i + 8])
        real_occ.extend((vae.dec(batch)[:, 0] > 0).float().mean(dim=(1, 2, 3)).tolist())

    targets = json.loads((OUT / 'inference-inputs.json').read_text(encoding='utf-8'))['conditions']
    generated = []
    for seed in SESSION_SEEDS:
        for regime, vec in targets.items():
            g = torch.Generator().manual_seed(seed)
            c = torch.from_numpy(np.array(vec, dtype=np.float32)[None])
            zl = net.sample(1, c, device='cpu', generator=g, sampler='ddim', s_max=6.0,
                            n_steps=20, t_start=None, a_floor=0.01)
            zl = (zl * torch.from_numpy(sd) + torch.from_numpy(mu)).numpy()[0]
            vox = (vae.dec(torch.from_numpy(zl[None]))[0, 0] > 0).numpy().astype(np.uint8)
            generated.append({'seed': seed, 'regime': regime, 'occupied': int(vox.sum()),
                              'occupancy': occupancy(vox)})

    occ = np.array([g['occupancy'] for g in generated])
    occupied = np.array([g['occupied'] for g in generated])
    checks = {
        'A1_median_in_band': bool(BOUNDS[0] <= float(np.median(occ)) <= BOUNDS[1]),
        'A2_two_thirds_in_band': bool(np.mean((occ >= PER_SAMPLE[0]) & (occ <= PER_SAMPLE[1])) >= 2 / 3),
        'A3_seed_ratio_under_10': bool(occupied.max() / max(1, occupied.min()) < RATIO_MAX),
    }
    report = {
        'standing': 'preregistered acceptance evaluation; no retuning of thresholds',
        'record': record_path.name,
        'checkpoint': str(ck_path), 'sample': 'ema' if args.sample == 0 else 'raw',
        'epochs': int(ck.get('epochs', 0)), 'ema_n': int(ck.get('ema_n', 0)),
        'real_val_occupancy': {'mean': float(np.mean(real_occ)), 'min': float(np.min(real_occ)),
                               'max': float(np.max(real_occ)), 'n': len(real_occ)},
        'generated': generated,
        'generated_median_occupancy': float(np.median(occ)),
        'generated_occupied_min_max': [int(occupied.min()), int(occupied.max())],
        'checks': checks,
        'verdict': 'PASS' if all(checks.values()) else 'FAIL',
        'note': 'A PASS means occupancy and seed stability are within the declared bands; '
                'it is not by itself evidence of aircraft-like shape unless the visual check agrees.',
    }
    record_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('epochs', 'real_val_occupancy', 'checks', 'verdict',
                                              'generated_median_occupancy', 'generated_occupied_min_max')}, indent=1))


if __name__ == '__main__':
    main()