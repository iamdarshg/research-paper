"""Decode-space diagnostic: is the latent unconditional-mean image aircraft-like?

If decoding the training-set latent mean gives a plausible airframe, the decoder and the
occupancy distribution are sound and the failure is in how the prior *samples* (the
sampling/thresholding coupling), not in occupancy modelling itself. This asks a question
the retrain could not answer, and it can be run in under a minute.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RETRAIN = HERE / 'pilot_epoch3000_v2' / 'retrain'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    ldm = load(frozen['model']['frozen_copy'], '_ds_ldm')
    with np.load(frozen['normalization']['frozen_copy']) as z:
        train, mu, sd = z['train'], z['mu'], z['sd']
        val_raw = z['val_raw'][:8]

    vae_ck = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vae_ck['ch'], base=vae_ck['base'], down=8, hi=vae_ck.get('hi', 8))
    vae.load_state_dict(vae_ck['sd'], strict=True)
    vae.eval()

    def stats(logits):
        vox = (logits[:, 0] > 0)
        return {'occ': float(vox.float().mean()),
                'per_sample_occ': [round(float(v), 4) for v in vox.float().mean(dim=(1, 2, 3))]}

    mean_norm = torch.from_numpy(train.mean(axis=0, keepdims=True)).float()   # all-zero after whitening
    mean_raw = mean_norm * torch.from_numpy(sd) + torch.from_numpy(mu)
    out = {
        'standing': 'decode-space diagnostic; no training',
        'latent_global_mean_norm_max': float(mean_norm.abs().max()),
        'decode_global_mean': stats(vae.dec(mean_raw)),
        'decode_real_val': stats(vae.dec(torch.from_numpy(val_raw))),
    }

    # Per-timestep occupancy of the true train data is not the same as the mean; also decode
    # a few random train latent vectors (not samples) to show the decoder's ceiling.
    rng = np.random.default_rng(0)
    picks = train[rng.choice(len(train), size=4, replace=False)]
    out['decode_random_train_latents'] = stats(vae.dec(torch.from_numpy(picks) * torch.from_numpy(sd) + torch.from_numpy(mu)))

    # Does threshold choice change the mean's occupancy materially?
    sweep = {}
    for thr in (-2.0, -1.0, 0.0, 1.0):
        logits = vae.dec(mean_raw)
        sweep[str(thr)] = float((logits[:, 0] > thr).float().mean())
    out['mean_threshold_sweep_occ'] = sweep
    (HERE / 'pilot_epoch3000_v2' / 'decode-space-diagnostic.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()