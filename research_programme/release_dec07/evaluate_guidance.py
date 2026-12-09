"""Held-out guidance selection and structural comparison against real validation shapes.

Preregistered before looking at the numbers:

* `w` is selected on HELD-OUT seeds (9001/9002), never the seeds used earlier (17/99/1234).
* "aircraft-like" is judged on structure, not occupancy alone: connected-component count
  and per-shape occupancy compared with the real validation distribution.
* A shape passes only if it has 1-3 components of >=100 voxels each (real designs are
  mostly one dominant body), which is what a plausible airframe looks like at 48^3.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
PILOT = HERE / 'pilot_epoch3000_v2'
RETRAIN = PILOT / 'retrain'
HELD_OUT = (9001, 9002, 9003)
CANDIDATE_W = (3.0, 4.0, 5.0, 6.0)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def structure(vox):
    lab, n = ndimage.label(vox)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    big = sizes[sizes >= 100]
    return {'occupied': int(vox.sum()), 'occupancy': float(vox.mean()),
            'components': int(n), 'big_components': int(len(big)),
            'largest': int(sizes.max() if n else 0),
            'aircraft_like': bool(1 <= len(big) <= 3 and sizes.max() >= 100)}


def main():
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    ldm = load(frozen['model']['frozen_copy'], '_gv_ldm')
    with np.load(frozen['normalization']['frozen_copy']) as z:
        mu = torch.from_numpy(z['mu'].astype(np.float32))
        sd = torch.from_numpy(z['sd'].astype(np.float32))
        val_raw = z['val_raw'][:64]

    vc = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vc['ch'], base=vc['base'], down=8, hi=vc.get('hi', 8))
    vae.load_state_dict(vc['sd'], strict=True)
    vae.eval()

    real = [structure((vae.dec(torch.from_numpy(val_raw[i:i + 8]))[:, 0] > 0).numpy()[k])
            for i in range(0, len(val_raw), 8) for k in range(min(8, len(val_raw) - i))]
    real_aircraft = sum(r['aircraft_like'] for r in real)

    ck = torch.load(RETRAIN / 'diff_retrain.pt', map_location='cpu', weights_only=True)
    net = ldm.SpatialDiffusion(ch=ck['ch'], cond_dim=5, steps=ck['steps'], emb=ck['emb'],
                               lat=ck['lat'], pred=ck['pred'])
    weights = dict(ck['sd'])
    weights.update(ck.get('ema') or {})
    net.load_state_dict(weights, strict=True)
    net.eval()

    conds = json.loads((PILOT / 'inference-inputs.json').read_text(encoding='utf-8'))['conditions']
    by_w = {}
    for w in CANDIDATE_W:
        rows = []
        for seed in HELD_OUT:
            for regime, vec in conds.items():
                g = torch.Generator().manual_seed(seed)
                zz = net.sample(1, torch.from_numpy(np.array(vec, dtype=np.float32))[None],
                                device='cpu', w=w, generator=g, sampler='ddim', s_max=6.0,
                                n_steps=20, t_start=None, a_floor=0.01)
                vox = (vae.dec(zz * sd + mu)[0, 0] > 0).numpy()
                rows.append({'seed': seed, 'regime': regime, **structure(vox)})
        passing = sum(r['aircraft_like'] for r in rows)
        by_w[w] = {'rows': rows, 'aircraft_like': passing, 'of': len(rows),
                   'median_occupancy': float(np.median([r['occupancy'] for r in rows]))}

    best = max(CANDIDATE_W, key=lambda w: (by_w[w]['aircraft_like'], -abs(w - 4.0)))
    report = {'standing': 'held-out guidance selection; threshold not tuned', 'epochs': int(ck['epochs']),
              'held_out_seeds': HELD_OUT, 'real_val': {'aircraft_like': real_aircraft, 'of': len(real)},
              'by_w': {str(k): {kk: vv for kk, vv in v.items() if kk != 'rows'} for k, v in by_w.items()},
              'selected_w': best,
              'selected_detail': by_w[best]['rows']}
    (PILOT / 'guidance-heldout.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('epochs', 'real_val', 'by_w', 'selected_w')}, indent=1))


if __name__ == '__main__':
    main()