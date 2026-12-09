"""Steering test: does asking for an arm count produce that arm count?

Preregistered BEFORE any arm-conditioned checkpoint was sampled.

For each conditionable arm count in {2, 3, 4, 6}:
  * sample 5 seeds with that one-hot condition
  * measure the dominant rotational harmonic of each decoded planform
    (same estimator as build_arm_labels.py, so labels and measurement agree)
  * report a 4x4 confusion matrix and the diagonal accuracy

Pass criteria (all must hold):
  S1 diagonal accuracy >= 50 % (random would be 25 %)
  S2 the correct class is the argmax of each requested row
  S3 median occupancy of steered samples stays inside the corpus range 1.0-3.5 %

A failure here means the paper cannot claim steerable generation and the claim must be
retracted in the manuscript rather than softened.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE / 'fastrun-arm'
CONDROWS = HERE / 'pilot_epoch3000_v2' / 'retrain'
SEEDS = (10001, 10002, 10003, 10004, 10005)
TARGET_ARMS = (2, 3, 4, 6)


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


def arm_of(vox: np.ndarray) -> int:
    top = vox.max(axis=2)
    ys, xs = np.nonzero(top)
    if ys.size < 16:
        return 0
    th = np.arctan2(ys - ys.mean(), xs - xs.mean())
    bins = ((th + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    prof = np.zeros(36)
    np.add.at(prof, bins, 1.0)
    power = np.abs(np.fft.rfft(prof)) ** 2
    total = power[1:].sum()
    return 0 if total <= 0 else int(np.argmax(power[1:13]) + 1)


def main():
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    classes = json.loads((RUN / 'arm-classes.json').read_text())['classes']
    frozen = json.loads((CONDROWS / 'frozen-inputs.json').read_text())
    spec = importlib.util.spec_from_file_location('_steer_ldm', frozen['model']['frozen_copy'])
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
    ck = load_stable(RUN / 'fast_prior.pt')
    model = fp.Diffusion(ch=96, cond_dim=len(classes), emb=256)
    model.load_state_dict(ck['sd'])
    model.eval()

    matrix = {a: {b: 0 for b in TARGET_ARMS} for a in TARGET_ARMS}
    occ_all = []
    for requested in TARGET_ARMS:
        if requested not in classes:
            raise SystemExit(f'arm class {requested} was not trained')
        onehot = torch.zeros(1, len(classes))
        onehot[0, classes.index(requested)] = 1.0
        for seed in SEEDS:
            zz = model.sample(1, onehot, device='cpu', w=1.5,
                              generator=torch.Generator().manual_seed(seed), n_steps=50)
            vox = (vae.dec(zz * sd + mu)[0, 0] > 0).numpy()
            got = arm_of(vox)
            occ_all.append(float(vox.mean()))
            if got in matrix[requested]:
                matrix[requested][got] += 1
            else:
                matrix[requested]['other'] = matrix[requested].get('other', 0) + 1

    total = sum(sum(r.get(b, 0) for b in TARGET_ARMS) for r in matrix.values())
    hits = sum(matrix[a][a] for a in TARGET_ARMS)
    row_argmax_ok = all(
        max(TARGET_ARMS, key=lambda b: matrix[a].get(b, 0)) == a for a in TARGET_ARMS)
    checks = {
        'S1_diagonal_ge_50pct': bool(hits / max(total, 1) >= 0.5),
        'S2_row_argmax_matches': bool(row_argmax_ok),
        'S3_occupancy_in_corpus_range': bool(0.010 <= float(np.median(occ_all)) <= 0.035),
    }
    report = {
        'standing': 'preregistered steering test; criteria fixed before sampling',
        'epoch': int(ck['epoch']), 'w': 1.5, 'seeds': list(SEEDS),
        'classes': classes, 'confusion': matrix,
        'diagonal_accuracy': hits / max(total, 1),
        'median_occupancy': float(np.median(occ_all)),
        'checks': checks,
        'verdict': 'PASS' if all(checks.values()) else 'FAIL',
    }
    (RUN / 'steering-test.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()