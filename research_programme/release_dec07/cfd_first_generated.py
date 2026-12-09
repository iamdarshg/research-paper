"""First fluid evaluation of GENERATED geometry.

Until now no generated geometry had ever reached the CFD stage, which is the paper's
defining claim and its largest evidence hole. This script closes that hole in the most
bounded way available: the repository's own D3Q27 lattice-Boltzmann solver at 32^3 with a
capped step count, run on generated shapes and on real corpus shapes as a control.

It does NOT claim physical validation. It produces comparable drag coefficients among
generated and real geometries under identical solver settings, which is exactly what the
paper's "CFD-informed" framing requires: a relative measure that discriminates
geometries, with its limitations stated.

Bounded: fixed grid, fixed steps, fixed sample counts. No external solver, no meshing.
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
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'CLI'))

RUN = HERE / 'fastrun-arm'
RETRAIN = HERE / 'pilot_epoch3000_v2' / 'retrain'
OUT = RUN / 'cfd-generated'
GRID = 32
STEPS = 200
N_EACH = 6
TEMP = 0.7

torch.set_grad_enabled(False)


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


def resample48to(grid: int, vox: np.ndarray) -> np.ndarray:
    """Map a 48^3 occupancy volume onto grid^3, preserving any occupied cell.

    48 is not divisible by every grid size (48/32 is not an integer), so voxels are
    assigned by integer index mapping rather than block reduction; a target cell is
    occupied if any source voxel maps to it.
    """
    src = vox.shape[0]
    idx = (np.arange(src) * grid) // src
    out = np.zeros((grid, grid, grid), dtype=bool)
    np.logical_or.at(out, (idx[:, None, None], idx[None, :, None], idx[None, None, :]), vox)
    return out.astype(np.float32)


def main():
    from cfd_simulator import CFDConfig, AdvancedCFDSimulator

    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('_cfd_ldm', frozen['model']['frozen_copy'])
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

    sys.path.insert(0, str(HERE))
    import fast_prior as fp
    classes = json.loads((RUN / 'arm-classes.json').read_text(encoding='utf-8'))['classes']
    ck = load_stable(RUN / 'fast_prior.pt')
    model = fp.Diffusion(ch=96, cond_dim=len(classes), emb=256)
    model.load_state_dict(ck['sd'])
    model.eval()

    device = torch.device('cuda')
    sim = AdvancedCFDSimulator(CFDConfig(base_grid_resolution=GRID, simulation_steps=STEPS,
                                        device_id=0, use_amr=False, validation_probability=0.0), device)

    def evaluate(vox48, tag):
        grid = torch.from_numpy(resample48to(GRID, vox48))  # solver expects a 3D grid, not batched
        if float(grid.sum()) == 0:
            return {'tag': tag, 'empty': True}
        t0 = time.time()
        rep = sim.simulate_aerodynamics(grid.to(device).float(), steps=STEPS)
        keys = sorted(rep.keys()) if isinstance(rep, dict) else []
        return {'tag': tag, 'sec': round(time.time() - t0, 1), 'keys': keys,
                'values': {k: (float(v) if isinstance(v, (int, float)) else None) for k, v in rep.items()}}

    results = []
    for k in range(N_EACH):
        want = (2, 3, 4, 6)[k % 4]
        oh = torch.zeros(1, len(classes))
        oh[0, classes.index(want)] = 1.0
        zz = model.sample(1, oh, device='cpu', w=1.5,
                          generator=torch.Generator().manual_seed(97000 + k), n_steps=50, temp=TEMP)
        vox = (vae.dec(zz * sd + mu)[0, 0] > 0).numpy()
        results.append(evaluate(vox, f'generated-{k}-arms{want}'))
    for k in range(N_EACH):
        zr = tr[500 + k]
        vox = (vae.dec(zr.view(1, 96, 6, 6, 6) * sd + mu)[0, 0] > 0).numpy()
        results.append(evaluate(vox, f'real-{k}'))

    OUT.mkdir(exist_ok=True)
    path = OUT / f'cfd-first-{time.strftime("%Y%m%dT%H%M%S")}.json'
    path.write_text(json.dumps({
        'standing': ('first fluid evaluation of GENERATED geometry; repository D3Q27 LBM, '
                     f'{GRID}^3, {STEPS} steps; NOT physical validation, a relative comparison '
                     'between generated and real geometries under identical settings'),
        'grid': GRID, 'steps': STEPS, 'n_each': N_EACH,
        'results': results,
    }, indent=2), encoding='utf-8')
    print(json.dumps({'wrote': path.name,
                      'sample_keys': results[0].get('keys', []),
                      'sample_values': results[0].get('values', {})}, indent=1))


if __name__ == '__main__':
    main()