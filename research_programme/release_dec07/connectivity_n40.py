"""Connectivity comparison with an adequate sample size, on the frozen model.

Why this exists: the earlier connectivity claim rested on 5 draws, whose exact 95 %
interval for 1/5 is 0.5-71.6 %. An independent reviewer correctly called that too weak
for any statement. This script uses 40 draws (the same count as the matched real control)
and reports exact binomial intervals, plus a paired comparison on the same decoder.

It only reads the frozen checkpoint and the frozen decoder. It does not train, and it does
not overwrite any result record: a new timestamped file is written each run.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

HERE = Path(__file__).resolve().parent
RUN = HERE / 'fastrun-arm'
RETRAIN = HERE / 'pilot_epoch3000_v2' / 'retrain'
N = 40
SEED_BASE = 20000


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95 % interval via the beta quantiles, without scipy.stats."""
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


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
    spec = importlib.util.spec_from_file_location('_conn_ldm', frozen['model']['frozen_copy'])
    ldm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ldm)
    vc = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vc['ch'], base=vc['base'], down=8, hi=vc.get('hi', 8))
    vae.load_state_dict(vc['sd'], strict=True)
    vae.eval()
    z = np.load(frozen['normalization']['frozen_copy'], allow_pickle=False)
    mu = torch.from_numpy(z['mu'].astype(np.float32))
    sd = torch.from_numpy(z['sd'].astype(np.float32))

    sys.path.insert(0, str(HERE))
    import fast_prior as fp
    classes = json.loads((RUN / 'arm-classes.json').read_text(encoding='utf-8'))['classes']
    ck = load_stable(RUN / 'fast_prior.pt')
    model = fp.Diffusion(ch=96, cond_dim=len(classes), emb=256)
    model.load_state_dict(ck['sd'])
    model.eval()

    def components(vox):
        _, n = ndimage.label(vox, structure=np.ones((3, 3, 3)))
        return int(n)

    # matched control: real latents through the SAME decoder and threshold
    val_raw = z['val_raw'][:40]
    real = []
    for i in range(0, len(val_raw), 8):
        out = (vae.dec(torch.from_numpy(val_raw[i:i + 8]))[:, 0] > 0).numpy()
        for v in out:
            real.append({'components': components(v), 'occupancy': float(v.mean())})
    real_single = sum(1 for r in real if r['components'] == 1)

    gen = []
    for k in range(N):
        want = (2, 3, 4, 6)[k % 4]
        onehot = torch.zeros(1, len(classes))
        onehot[0, classes.index(want)] = 1.0
        seed = SEED_BASE + k
        zz = model.sample(1, onehot, device='cpu', w=1.5,
                          generator=torch.Generator().manual_seed(seed), n_steps=50)
        vox = (vae.dec(zz * sd + mu)[0, 0] > 0).numpy()
        gen.append({'seed': seed, 'requested_arms': want, 'components': components(vox),
                    'occupancy': float(vox.mean())})
    gen_single = sum(1 for g in gen if g['components'] == 1)

    g_lo, g_hi = clopper_pearson(gen_single, N)
    r_lo, r_hi = clopper_pearson(real_single, len(real))
    report = {
        'standing': 'connectivity with adequate n; exact binomial intervals; no overwrite',
        'checkpoint_epoch': int(ck['epoch']),
        'generated': {'n': N, 'single_component': gen_single, 'fraction': gen_single / N,
                      'ci95': [g_lo, g_hi],
                      'median_occupancy': float(np.median([g['occupancy'] for g in gen]))},
        'real_matched': {'n': len(real), 'single_component': real_single,
                         'fraction': real_single / len(real), 'ci95': [r_lo, r_hi],
                         'median_occupancy': float(np.median([r['occupancy'] for r in real]))},
        'paired_control': 'same decoder and threshold on both populations',
        'generated_rows': gen,
    }
    out = RUN / f"connectivity-n40-{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('checkpoint_epoch', 'generated', 'real_matched')}, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()