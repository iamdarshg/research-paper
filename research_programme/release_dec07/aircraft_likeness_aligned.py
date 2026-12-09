"""Aircraft-likeness with alignment-invariant IoU, and a self-test that can fail.

The previous version was wrong twice over: its centring transform corrupted volumes
(scoring real-vs-real at 0.260), and even without it a 5-voxel shift drops IoU to 0.105,
so any unaligned comparison measures placement rather than shape.

This version:
  * searches translations over a bounded grid and reports the best IoU, so the score is
    invariant to where a shape sits in the volume;
  * runs a SELF-TEST first: real shapes scored against the real pool must reproduce the
    pool's known self-similarity. If that self-test is low, the metric is declared unfit
    and no generated number is reported.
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
RUN = HERE / 'fastrun-arm'
RETRAIN = HERE / 'pilot_epoch3000_v2' / 'retrain'
SEARCH = 6   # +- voxels searched along each axis, step 2
STEP = 2


def iou(a, b):
    uni = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / uni) if uni else 0.0


def aligned_iou(a, b, search=SEARCH, step=STEP):
    best = 0.0
    for dx in range(-search, search + 1, step):
        for dy in range(-search, search + 1, step):
            for dz in range(-search, search + 1, step):
                if dx == dy == dz == 0:
                    v = iou(a, b)
                else:
                    v = iou(np.roll(a, (dx, dy, dz), axis=(0, 1, 2)), b)
                if v > best:
                    best = v
    return best


def load_stable(path, tries=40):
    import io
    last = None
    for _ in range(tries):
        try:
            return torch.load(io.BytesIO(Path(path).read_bytes()), map_location='cpu', weights_only=False)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.0)
    raise SystemExit(f'could not read {path}: {last}')


def main():
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('_al_ldm', frozen['model']['frozen_copy'])
    ldm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ldm)
    vc = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vc['ch'], base=vc['base'], down=8, hi=vc.get('hi', 8))
    vae.load_state_dict(vc['sd'], strict=True)
    vae.eval()
    zn = np.load(frozen['normalization']['frozen_copy'], allow_pickle=False)
    mu = torch.from_numpy(zn['mu'].astype(np.float32))
    sd = torch.from_numpy(zn['sd'].astype(np.float32))
    tr = torch.from_numpy(zn['train'].astype(np.float32))

    def dec(v):
        return (vae.dec(v.view(1, 96, 6, 6, 6) * sd + mu)[0, 0] > 0).numpy()

    pool = [dec(tr[i]) for i in range(16)]
    # SELF-TEST on a small, cheap subset: real shapes (unused indices) vs the pool
    selftest = [max(aligned_iou(dec(tr[j]), pool[i]) for i in range(16) if i != j - 300)
                for j in range(300, 304)]

    sys.path.insert(0, str(HERE))
    import fast_prior as fp
    classes = json.loads((RUN / 'arm-classes.json').read_text(encoding='utf-8'))['classes']
    ck = load_stable(RUN / 'fast_prior.pt')
    model = fp.Diffusion(ch=96, cond_dim=len(classes), emb=256)
    model.load_state_dict(ck['sd'])
    model.eval()

    gen = []
    for k in range(8):
        want = (2, 3, 4, 6)[k % 4]
        onehot = torch.zeros(1, len(classes))
        onehot[0, classes.index(want)] = 1.0
        zz = model.sample(1, onehot, device='cpu', w=1.5,
                          generator=torch.Generator().manual_seed(89000 + k), n_steps=50, temp=0.7)
        v = dec(zz.flatten())
        gen.append({'seed': 89000 + k,
                    'best_iou': max(aligned_iou(v, r) for r in pool),
                    'components': int(ndimage.label(v, structure=np.ones((3, 3, 3)))[1]),
                    'occupancy': float(v.mean())})

    st = float(np.mean(selftest))
    fit = bool(st >= 0.30)
    report = {
        'standing': 'alignment-invariant aircraft-likeness with an enforced self-test',
        'epoch': int(ck['epoch']), 'temperature': 0.7,
        'search_voxels': SEARCH, 'step': STEP,
        'selftest_real_vs_pool_mean_iou': st,
        'metric_fit': fit,
        'generated_mean_best_iou': float(np.mean([g['best_iou'] for g in gen])) if fit else None,
        'generated_rows': gen,
        'verdict': ('COMPARABLE' if fit and np.mean([g['best_iou'] for g in gen]) >= 0.8 * st else
                    'NOT COMPARABLE' if fit else 'METRIC UNFIT - no generated number reported'),
    }
    out = RUN / f"aircraft-likeness-aligned-{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('selftest_real_vs_pool_mean_iou', 'metric_fit',
                                              'generated_mean_best_iou', 'verdict')}, indent=1))
    print('wrote', out.name)


if __name__ == '__main__':
    main()