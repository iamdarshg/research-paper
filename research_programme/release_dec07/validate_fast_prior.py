"""Held-out statistical validation of the fast unconditional prior.

Preregistered criteria, fixed before this script was first run against the converged
checkpoint:

  V1 occupancy:   median generated occupancy within [real_min, real_max] observed on
                  the same decoder and resolution.
  V2 connectivity: at least 50 % of generated shapes are a single 26-connected
                  component (real: 100 %).
  V3 coverage:    at least 80 % of samples are non-empty (> 100 voxels).
  V4 spread:      the range of occupied voxels across seeds is < 10x.

Seeds are taken from a held-out set (10001+) never used for any training decision.
Results are reported for every seed, not a selection.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
PILOT = HERE / 'pilot_epoch3000_v2'
RETRAIN = PILOT / 'retrain'
RUN = HERE / 'fastrun-uncond'
SEEDS = (10001, 10002, 10003, 10004, 10005)

sys.path.insert(0, str(HERE))
import fast_prior as fp


def load_stable(path, tries=40):
    last = None
    for _ in range(tries):
        try:
            import io
            return torch.load(io.BytesIO(Path(path).read_bytes()), map_location='cpu', weights_only=False)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0)
    raise SystemExit(f'could not read {path}: {last}')


def main():
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('_val_ldm', frozen['model']['frozen_copy'])
    ldm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ldm)
    vc = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vc['ch'], base=vc['base'], down=8, hi=vc.get('hi', 8))
    vae.load_state_dict(vc['sd'], strict=True)
    vae.eval()
    z = np.load(frozen['normalization']['frozen_copy'], allow_pickle=False)
    mu = torch.from_numpy(z['mu'].astype(np.float32))
    sd = torch.from_numpy(z['sd'].astype(np.float32))
    val_raw = z['val_raw'][:40]

    def comps(vox):
        _, n = ndimage.label(vox, structure=np.ones((3, 3, 3)))
        return int(n)

    real = []
    for i in range(0, len(val_raw), 8):
        batch = torch.from_numpy(val_raw[i:i + 8])
        out = (vae.dec(batch)[:, 0] > 0).numpy()
        for v in out:
            real.append({'occupied': int(v.sum()), 'occupancy': float(v.mean()), 'components': comps(v)})

    ck = load_stable(RUN / 'fast_prior.pt')
    model = fp.Diffusion(ch=96, emb=256)
    model.load_state_dict(ck['sd'])
    model.eval()

    gen = []
    for seed in SEEDS:
        zz = model.sample(1, torch.zeros(1, 5), device='cpu', w=1.0,
                          generator=torch.Generator().manual_seed(seed), n_steps=50)
        vox = (vae.dec(zz * sd + mu)[0, 0] > 0).numpy()
        gen.append({'seed': seed, 'occupied': int(vox.sum()), 'occupancy': float(vox.mean()),
                    'components': comps(vox)})

    r_occ = np.array([r['occupancy'] for r in real])
    g_occ = np.array([g['occupancy'] for g in gen])
    occ = np.array([g['occupied'] for g in gen])
    checks = {
        'V1_occupancy_in_real_range': bool(float(np.median(g_occ)) >= float(r_occ.min()) and
                                           float(np.median(g_occ)) <= float(r_occ.max())),
        'V2_connectivity_ge_50pct': bool(np.mean([g['components'] == 1 for g in gen]) >= 0.5),
        'V3_coverage_ge_80pct': bool(np.mean(occ > 100) >= 0.8),
        'V4_spread_lt_10x': bool(occ.max() / max(1, occ.min()) < 10),
    }
    report = {
        'standing': 'held-out statistical validation; criteria fixed before the run',
        'checkpoint_epoch': int(ck['epoch']),
        'real': {'n': len(real), 'occupancy_mean': float(r_occ.mean()),
                 'occupancy_min': float(r_occ.min()), 'occupancy_max': float(r_occ.max()),
                 'single_component_fraction': float(np.mean([r['components'] == 1 for r in real]))},
        'generated': gen,
        'generated_median_occupancy': float(np.median(g_occ)),
        'checks': checks,
        'verdict': 'PASS' if all(checks.values()) else 'FAIL',
    }
    (RUN / 'validation-heldout.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()