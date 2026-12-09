"""Hypothesis test: conditioning path versus prior quality.

H1: the frozen training-time conditioning transform (`c + drop*(t/steps)` on an
    already-normalised 5-vector) is the defect. Then the unconditional branch should
    decode to sane occupancy while the conditional branch collapses.
H2: the prior itself fails. Then both branches are sparse.

Read-only: loads checkpoints, samples on CPU, decodes with the frozen VAE. No training.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PILOT = HERE / 'pilot_epoch3000_v2'
RETRAIN = PILOT / 'retrain'
OUT = PILOT / 'conditioning-vs-prior.json'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    preflight = json.loads((PILOT / 'preflight.json').read_text(encoding='utf-8'))
    prior_path = Path(preflight['sources']['prior']['path'])

    ldm = load(frozen['model']['frozen_copy'], '_h_ldm')
    with np.load(frozen['normalization']['frozen_copy']) as z:
        mu = torch.from_numpy(z['mu'].astype(np.float32))
        sd = torch.from_numpy(z['sd'].astype(np.float32))
        val_raw = z['val_raw'][:32]

    vae_ck = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vae_ck['ch'], base=vae_ck['base'], down=8, hi=vae_ck.get('hi', 8))
    vae.load_state_dict(vae_ck['sd'], strict=True)
    vae.eval()

    def occ_of(z_norm):
        z = z_norm * sd + mu
        return float((vae.dec(z)[:, 0] > 0).float().mean())

    report = {'real_val_occupancy': float((vae.dec(torch.from_numpy(val_raw))[:, 0] > 0).float().mean())}

    conditions = json.loads((PILOT / 'inference-inputs.json').read_text(encoding='utf-8'))['conditions']
    dash = torch.from_numpy(np.array(conditions['dash'], dtype=np.float32))[None]
    samples = {}
    for name, ck_path in (('epoch3000', prior_path), ('retrain89', RETRAIN / 'diff_retrain.pt')):
        ck = torch.load(ck_path, map_location='cpu', weights_only=True)
        net = ldm.SpatialDiffusion(ch=ck['ch'], cond_dim=5, steps=ck['steps'], emb=ck['emb'],
                                   lat=ck['lat'], pred=ck['pred'])
        weights = dict(ck['sd'])
        weights.update(ck.get('ema') or {})
        net.load_state_dict(weights, strict=True)
        net.eval()
        for label, wcfg in (('unconditional_w0', 0.0), ('conditional_w1', 1.0)):
            for seed in (17, 99):
                g = torch.Generator().manual_seed(seed)
                z = net.sample(1, dash, device='cpu', w=wcfg, generator=g, sampler='ddim',
                               s_max=6.0, n_steps=20, t_start=None, a_floor=0.01)
                samples[f'{name}/{label}/seed{seed}'] = occ_of(z)
    report['samples'] = samples

    # Quantitative note on the training-time conditioning offset.
    tgt = json.loads(Path(frozen['targets']['frozen_copy']).read_text(encoding='utf-8'))
    rows = [r['target_normalised'] for r in tgt['regimes'].values()] if 'regimes' in tgt else []
    if rows:
        arr = np.array(rows, dtype=np.float64)
        report['regime_target_abs_mean'] = float(np.abs(arr).mean())
    report['offset_note'] = ('training used c_eff = c + drop*(t/steps) where c is the '
                             'normalised 5-vector; at p_drop=0.15 the null branch sees c~0. '
                             'Compare unconditional_w0 (null-conditioned) against conditional_w1.')
    report['hypothesis'] = ('H1 supported if unconditional_w0 occupancy >> conditional_w1; '
                            'H2 supported if both are sparse relative to real_val_occupancy')
    OUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()