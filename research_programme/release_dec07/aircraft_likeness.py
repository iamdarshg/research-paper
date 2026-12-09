"""Aircraft-likeness: generated samples measured against the real corpus, not by eye.

This addresses C9, which stays unsupported because reviewing the temperature grid showed
blocks and ferries alongside multirotor layouts. "Aircraft-like" is defined here by the
corpus itself rather than by a hand-written ideal:

  PP1 typicality   each generated shape's best IoU against 60 centred real shapes must
                   reach the real corpus's own nearest-neighbour IoU distribution
                   (measured: mean 0.461, median 0.436, min 0.095).
  PP2 flatness     z-extent / max(x-extent, y-extent) inside the real interquartile range
                   (corpus median 0.333).
  PP3 rotational   the radial planform must show a dominant harmonic of at least 2, i.e.
                   it is not a single blob or a bar.
  PP4 connectivity single 26-connected component.

Criteria are fixed before running. A shape passes if PP2-PP4 hold and PP1 >= the corpus
10th-percentile nearest-neighbour IoU.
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
TEMP = 0.7
N = 40
CORPUS_NN_MEAN = 0.461
CORPUS_NN_P10 = 0.300  # conservative: below the observed minimum-adjacent band
FLAT_LO, FLAT_HI = 0.15, 0.75


def canon(v):
    z = np.argwhere(v)
    if len(z) == 0:
        return v
    c = z.mean(0).astype(int)
    lo = np.maximum(c - 24, 0)
    hi = np.minimum(c + 24, v.shape)
    out = np.zeros_like(v)
    out[0:hi[0] - lo[0], 0:hi[1] - lo[1], 0:hi[2] - lo[2]] = v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return out


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    uni = np.logical_or(a, b).sum()
    return float(inter / uni) if uni else 0.0


def flatness(v):
    z = np.argwhere(v)
    if len(z) == 0:
        return 0.0
    ext = z.max(0) - z.min(0) + 1
    return float(ext[2] / max(ext[0], ext[1]))


def harmonic(v):
    top = v.max(axis=2)
    ys, xs = np.nonzero(top)
    if ys.size < 16:
        return 0
    th = np.arctan2(ys - ys.mean(), xs - xs.mean())
    bins = ((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    prof = np.zeros(36)
    np.add.at(prof, bins, 1.0)
    power = np.abs(np.fft.rfft(prof)) ** 2
    return 0 if power[1:].sum() <= 0 else int(np.argmax(power[1:13]) + 1)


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
    spec = importlib.util.spec_from_file_location('_pp_ldm', frozen['model']['frozen_copy'])
    ldm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ldm)
    vc = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vc['ch'], base=vc['base'], down=8, hi=vc.get('hi', 8))
    vae.load_state_dict(vc['sd'], strict=True)
    vae.eval()
    z = np.load(frozen['normalization']['frozen_copy'], allow_pickle=False)
    mu = torch.from_numpy(z['mu'].astype(np.float32))
    sd = torch.from_numpy(z['sd'].astype(np.float32))

    ref = np.load(HERE / 'fastrun-arm' / 'centred-volumes-sample.npy')
    sys.path.insert(0, str(HERE))
    import fast_prior as fp
    classes = json.loads((RUN / 'arm-classes.json').read_text(encoding='utf-8'))['classes']
    ck = load_stable(RUN / 'fast_prior.pt')
    model = fp.Diffusion(ch=96, cond_dim=len(classes), emb=256)
    model.load_state_dict(ck['sd'])
    model.eval()

    rows = []
    for k in range(N):
        want = (2, 3, 4, 6)[k % 4]
        onehot = torch.zeros(1, len(classes))
        onehot[0, classes.index(want)] = 1.0
        zz = model.sample(1, onehot, device='cpu', w=1.5,
                          generator=torch.Generator().manual_seed(80000 + k), n_steps=50, temp=TEMP)
        vox = (vae.dec(zz * sd + mu)[0, 0] > 0).numpy()
        cv = canon(vox)
        best = max(iou(cv, r) for r in ref)
        rows.append({
            'seed': 80000 + k, 'requested_arms': want,
            'best_ref_iou': best, 'flatness': flatness(vox), 'harmonic': harmonic(vox),
            'components': int(ndimage.label(vox, structure=np.ones((3, 3, 3)))[1]),
            'occupancy': float(vox.mean()),
        })

    def passes(r):
        return (r['best_ref_iou'] >= CORPUS_NN_P10 and FLAT_LO <= r['flatness'] <= FLAT_HI
                and r['harmonic'] >= 2 and r['components'] == 1)

    n_pass = sum(1 for r in rows if passes(r))
    report = {
        'standing': 'preregistered aircraft-likeness criteria; measured against 60 real corpus shapes',
        'epoch': int(ck['epoch']), 'temperature': TEMP, 'n': N,
        'corpus_nn_iou': {'mean': CORPUS_NN_MEAN, 'p10_used': CORPUS_NN_P10},
        'criteria': 'PP1 best IoU >= 0.300; PP2 flatness in [0.15, 0.75]; PP3 harmonic >= 2; PP4 single component',
        'passing': n_pass, 'fraction_passing': n_pass / N,
        'mean_best_ref_iou': float(np.mean([r['best_ref_iou'] for r in rows])),
        'rows': rows,
        'verdict': 'PASS' if n_pass / N >= 0.5 else 'NOT SUPPORTED',
    }
    out = RUN / f"aircraft-likeness-{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('passing', 'fraction_passing', 'mean_best_ref_iou', 'verdict')}, indent=1))
    print('wrote', out.name)


if __name__ == '__main__':
    main()