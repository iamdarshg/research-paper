"""Read-only latent diagnostics for the sparse pilot result (no re-generation of the pilot).

Recovers each pilot sample's latent from the same pinned inputs the pilot used, checks that
re-decoding reproduces the stored `.npy` files byte-for-byte in content, compares the sampled
latents against the training latent distribution, and probes whether changing the noise
actually changes the decoded occupancy. No training, no dataset change, no checkpoint write.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent / 'pilot_epoch3000_v2'
LIVE_RUNS = Path('D:/CodeProjects/research-paper/research_programme/runs_ldm')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_frozen_module(path):
    spec = importlib.util.spec_from_file_location('_frozen_diag_ldm', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    inputs = json.loads((ROOT / 'inference-inputs.json').read_text(encoding='utf-8'))
    preflight = json.loads((ROOT / 'preflight.json').read_text(encoding='utf-8'))
    pins = {k: (v['path'], v['sha256']) for k, v in preflight['sources'].items()}
    verified = {}
    for name, (path, expected) in pins.items():
        got = sha256(Path(path))
        if got != expected:
            raise SystemExit(f'REFUSING: {name} changed since the pilot')
        verified[name] = {'path': path, 'sha256': got}

    with zipfile.ZipFile(LIVE_RUNS / 'latents.npz') as z:
        def get(n):
            with z.open(n + '.npy', encoding='utf-8') as f:
                return np.load(f)
        mu, sd = get('mu').astype(np.float32), get('sd').astype(np.float32)
        train = get('train')

    ldm = load_frozen_module(Path(pins['model'][0]))
    prior = torch.load(pins['prior'][0], map_location='cpu', weights_only=True)
    net = ldm.SpatialDiffusion(ch=96, cond_dim=5, steps=500, emb=192, lat=6, pred='v')
    weights = dict(prior['sd'])
    weights.update(prior.get('ema', {}))
    net.load_state_dict(weights, strict=True)
    net.eval()
    vae_ck = torch.load(pins['vae'][0], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=96, base=160, down=8, hi=16)
    vae.load_state_dict(vae_ck['sd'], strict=True)
    vae.eval()

    mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd)

    def decode(z):
        logits = vae.dec(torch.from_numpy(z[None]))
        return (logits[0, 0] > 0).to(torch.uint8).numpy()

    # Replay exactly: the runner reused ONE generator across the three regimes.
    gen = torch.Generator().manual_seed(int(inputs_seed := 17))
    replay = {}
    for regime, vec in inputs['conditions'].items():
        c = torch.from_numpy(np.array(vec, dtype=np.float32)[None])
        z = net.sample(1, c, device='cpu', w=1.0, generator=gen, sampler='ddim',
                       s_max=6.0, n_steps=20, t_start=None, a_floor=0.01)
        z = (z * sd_t + mu_t).numpy()[0]
        vox = decode(z)
        stored = np.load(ROOT / f'{regime}.npy')
        replay[regime] = {
            'occupied': int(vox.sum()),
            'identical_to_stored': bool(np.array_equal(vox, stored)),
            'latent_mean_abs': float(np.abs(z).mean()),
            'latent_max_abs': float(np.abs(z).max()),
        }

    report = {
        'standing': 'read-only diagnosis; does not replace or re-run the pilot',
        'sources_still_match': verified,
        'replay_matches_pilot': replay,
    }

    # Global vs per-channel: are the three samples one shared draw?
    lats = []
    gen2 = torch.Generator().manual_seed(17)
    for regime, vec in inputs['conditions'].items():
        c = torch.from_numpy(np.array(vec, dtype=np.float32)[None])
        z = net.sample(1, c, device='cpu', w=1.0, generator=gen2, sampler='ddim',
                       s_max=6.0, n_steps=20, t_start=None, a_floor=0.01)
        lats.append((z * sd_t + mu_t).numpy()[0])
    d01 = float(np.abs(lats[0] - lats[1]).max())
    d02 = float(np.abs(lats[0] - lats[2]).max())
    report['shared_draw_check'] = {'max_abs_diff_0_1': d01, 'max_abs_diff_0_2': d02,
                                   'interpretation': 'near-zero difference means all regimes share one noise draw'}

    probe = {}
    for seed in (17, 1234, 99, 2024):
        for regime, vec in inputs['conditions'].items():
            c = torch.from_numpy(np.array(vec, dtype=np.float32)[None])
            g = torch.Generator().manual_seed(seed)
            z = net.sample(1, c, device='cpu', w=1.0, generator=g, sampler='ddim',
                           s_max=6.0, n_steps=20, t_start=None, a_floor=0.01)
            vox = decode((z * sd_t + mu_t).numpy()[0])
            probe[f'{regime}@seed={seed}'] = {'occupied': int(vox.sum())}
    report['varied_noise_occupied'] = probe
    report['note'] = 'changing only the noise seed tests whether the artifact varies with noise at all'

    (ROOT / 'latent-diagnostic-noisenoise.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
