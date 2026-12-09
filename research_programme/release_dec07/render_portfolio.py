"""Render the portfolio figure used by the supplement (PDF, vector-stable).

Three guidance settings at the confirmed temperature, six samples per row, three
orthographic projections per sample. Deterministic: fixed seeds, frozen checkpoint.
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
OUT = HERE / 'figures' / 'final-portfolio.pdf'
# independent seed blocks per row: reusing one seed across guidance settings makes
# adjacent rows nearly identical (measured 0.79 IoU), hiding the effect the figure shows.
SEED_BLOCKS = {1.0: range(99000, 99006), 1.5: range(99100, 99106), 3.0: range(99200, 99206)}
WEIGHTS = (1.0, 1.5, 3.0)
TEMP = 0.7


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
    torch.set_grad_enabled(False)
    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('_pf_ldm', frozen['model']['frozen_copy'])
    ldm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ldm)
    vc = torch.load(frozen['vae']['frozen_copy'], map_location='cpu', weights_only=True)
    vae = ldm.SpatialVAE(ch=vc['ch'], base=vc['base'], down=8, hi=vc.get('hi', 8))
    vae.load_state_dict(vc['sd'], strict=True)
    vae.eval()
    zn = np.load(frozen['normalization']['frozen_copy'], allow_pickle=False)
    mu = torch.from_numpy(zn['mu'].astype(np.float32))
    sd = torch.from_numpy(zn['sd'].astype(np.float32))

    sys.path.insert(0, str(HERE))
    import fast_prior as fp
    classes = json.loads((RUN / 'arm-classes.json').read_text(encoding='utf-8'))['classes']
    ck = load_stable(RUN / 'fast_prior.pt')
    model = fp.Diffusion(ch=96, cond_dim=len(classes), emb=256)
    model.load_state_dict(ck['sd'])
    model.eval()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(WEIGHTS), 6 * 3, figsize=(18, 4.6), squeeze=False)
    connected = 0
    total = 0
    used = []
    for r, w in enumerate(WEIGHTS):
        for k, seed in enumerate(SEED_BLOCKS[w]):
            want = (2, 3, 4, 6)[k % 4]
            onehot = torch.zeros(1, len(classes))
            onehot[0, classes.index(want)] = 1.0
            zz = model.sample(1, onehot, device='cpu', w=w,
                              generator=torch.Generator().manual_seed(seed), n_steps=50, temp=TEMP)
            vox = (vae.dec(zz * sd + mu)[0, 0] > 0).numpy()
            _, ncomp = ndimage.label(vox, structure=np.ones((3, 3, 3)))
            total += 1
            connected += int(ncomp == 1)
            used.append((w, seed, int(ncomp), float(vox.mean())))
            for a, ax in enumerate(range(3)):
                col = k * 3 + a
                axes[r, col].imshow(vox.any(axis=ax), cmap='gray_r', interpolation='nearest')
                axes[r, col].set_xticks([])
                axes[r, col].set_yticks([])
                for spine in axes[r, col].spines.values():
                    spine.set_visible(False)
            if k == 0:
                axes[r, 0].set_ylabel(f'guidance {w}', fontsize=9)
    fig.tight_layout(pad=0.2)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, bbox_inches='tight')
    print(f'{OUT} written; {connected}/{total} single component')
    for w in WEIGHTS:
        rows=[u for u in used if u[0]==w]
        print(f'  w={w}: conn {sum(1 for u in rows if u[2]==1)}/{len(rows)}  occ {np.mean([u[3] for u in rows]):.4f}')


if __name__ == '__main__':
    main()