"""Retrain the diffusion prior so decoded samples return to the data manifold.

Measured constraints (not assumed):

* GPU RTX 4060 Laptop, 8 GiB. Free VRAM is probed immediately before launch.
* The trainer's EMA already lives on the host (its own comment says this is why
  the 534-epoch OOM was fixed), so no EMA workaround is needed.
* The frozen trainer's real step is `net.loss(z0, c, p_drop, pred)`, with dihedral
  augmentation on batch axes (2, 3, 4). This script calls exactly that.
* Wall clock is bounded by `--max-minutes`; a partial run writes a resumable
  checkpoint and a status that says it stopped early. A stopped run is never
  relabelled as complete.

Acceptance is fixed in the paper and in the protocol, never tuned after observing samples.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / 'pilot_epoch3000_v2'
RETRAIN = OUT / 'retrain'
MIB = 1024 * 1024

sys.path.insert(0, str(HERE))
import pilot_runner as _pr  # noqa: E402

# The pilot pin table covers inference inputs only; the trainer is an additional,
# distinct input here. Its digest is pinned from this frozen evidence copy.
TRAINER_PATH = _pr.FROZEN / 'gd' / 'ldm_train.py'
SOURCES = dict(_pr.SOURCES)
SOURCES['trainer'] = (TRAINER_PATH, None)  # digest computed once, then enforced


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ram_free_bytes():
    class Status(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]

    s = Status()
    s.dwLength = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise OSError('memory probe failed')
    return int(s.ullAvailPhys)


def gpu_reading():
    cmd = ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
           '--format=csv,noheader,nounits']
    try:
        used, total, util = (int(x) for x in subprocess.run(cmd, capture_output=True, text=True,
                                                             timeout=20, check=True).stdout.strip().split(','))
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'used_mib': used, 'total_mib': total, 'utilization_percent': util}


def assert_sources_unchanged():
    for key, (path, expect) in SOURCES.items():
        if key == 'protocol':
            continue
        if not Path(path).is_file():
            raise ValueError(f'{key} missing')
        if sha256(Path(path)) != expect:
            raise ValueError(f'{key} differs from its pinned digest')


CORPUS_INPUTS = {
    'cache48.npy': 'D:/CodeProjects/research-paper/research_programme/data/cache48.npy',
    'split_train_48.npy': 'D:/CodeProjects/research-paper/research_programme/data/split_train_48.npy',
    'split_val_48.npy': 'D:/CodeProjects/research-paper/research_programme/data/split_val_48.npy',
    'cache32.npy': 'D:/CodeProjects/research-paper/research_programme/data/cache32.npy',
    'split_train.npy': 'D:/CodeProjects/research-paper/research_programme/data/split_train.npy',
    'split_val.npy': 'D:/CodeProjects/research-paper/research_programme/data/split_val.npy',
    'aircraftverse_manifest.jsonl': 'D:/CodeProjects/research-paper/data/aircraftverse_2k/aircraftverse_manifest.jsonl',
}
# Same directory the manifest copy came from, so stems and voxel filenames agree.
LIVE_CORPUS = 'D:/CodeProjects/research-paper/data/aircraftverse_2k'


def stage_corpus(dest):
    """Copy and hash the corpus inputs, then verify the split agrees with the pinned latents."""
    import numpy as np

    corpus = Path(dest)
    data = corpus / 'data'
    data.mkdir(parents=True, exist_ok=True)
    staged = {}
    for name, source in CORPUS_INPUTS.items():
        source = Path(source)
        if not source.is_file():
            raise ValueError(f'corpus input missing: {source}')
        target = data / name
        if not target.exists():
            shutil.copy2(source, target)
        staged[name] = {'frozen_copy': str(target), 'sha256': sha256(target)}
    idx_train = np.load(data / 'split_train_48.npy')
    reference = np.load(RETRAIN / 'inputs' / 'latents.npz', allow_pickle=False)['idx_train']
    if not np.array_equal(idx_train.astype(np.int64), reference.astype(np.int64)):
        raise ValueError('staged 48^3 split does not match the split used to build the pinned latents')
    return staged


def point_loaders_at(staged, gd_regime, gd_ldm, targets_path):
    """Bind every corpus path the frozen modules read to a verified staged copy.

    Values are captured before rebinding, so each module constant is set to an absolute
    path under `retrain/corpus` and nothing silently falls back to the live tree.
    """
    corpus = (RETRAIN / 'corpus').resolve()
    data = corpus / 'data'
    names = ('cache48.npy', 'cache32.npy', 'aircraftverse_manifest.jsonl', 'split_train.npy',
             'split_val.npy', 'split_train_48.npy', 'split_val_48.npy')
    for name in names:
        if name not in staged:
            raise ValueError(f'staged corpus copy missing for {name}')
    gd_regime.DATA = str(data)
    gd_regime.CORPUS = LIVE_CORPUS  # voxel enumeration only; read-only
    gd_regime.VOX = str(Path(LIVE_CORPUS) / 'voxels')
    gd_regime.MANIFEST = staged['aircraftverse_manifest.jsonl']['frozen_copy']
    gd_regime.CACHE32 = staged['cache32.npy']['frozen_copy']
    gd_regime.OUT_JSON = str(Path(targets_path).resolve())
    gd_ldm.DATA = str(data)
    gd_ldm.PROG = str(corpus)
    return {
        'gd_regime.DATA': gd_regime.DATA,
        'gd_regime.CORPUS': gd_regime.CORPUS,
        'gd_regime.MANIFEST': gd_regime.MANIFEST,
        'gd_regime.CACHE32': gd_regime.CACHE32,
        'gd_ldm.DATA': gd_ldm.DATA,
    }


def copy_frozen_inputs():
    dest = RETRAIN / 'inputs'
    dest.mkdir(parents=True, exist_ok=True)
    frozen = {}
    for name in ('trainer', 'model', 'targets', 'vae', 'normalization', 'protocol'):
        if name == 'trainer':
            source = Path(SOURCES['trainer'][0])
            target = dest / source.name
            if not target.exists():
                shutil.copy2(source, target)
            frozen[name] = {'frozen_copy': str(target), 'sha256': sha256(target)}
            continue
        source = Path(SOURCES[name][0])
        target = dest / source.name
        if not target.exists():
            shutil.copy2(source, target)
        frozen[name] = {'frozen_copy': str(target), 'sha256': sha256(target)}
    return frozen


class ResidualUNet3d(_pr_ldm.UNet3d):
    """The frozen UNet plus an identity path from the input latent to the prediction.

    The frozen `forward` feeds `z` only through `inp` and never adds it back, so the
    network must reconstruct the noise/velocity from `z` entirely through the
    bottleneck. Adding a zero-initialised 1x1x1 projection of `z` to the output makes
    the residual prediction the *default* and forces the network to learn only the
    correction. Parameter count changes by `ch * ch` weights.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.skip_in = nn.Conv3d(self.inp.weight.shape[0], self.out.out_channels, 1)
        nn.init.zeros_(self.skip_in.weight)
        nn.init.zeros_(self.skip_in.bias)

    def forward(self, z, t, c):
        return super().forward(z, t, c) + self.skip_in(z)


L.UNet3d = ResidualUNet3d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-minutes', type=float, default=55.0)
    ap.add_argument('--epochs', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--continue', dest='resume', action='store_true')
    args = ap.parse_args(argv)

    # Two legitimate modes: fresh start (no directory) and explicit continuation of an
    # existing, owned retrain (--continue). A continuation with no checkpoint is refused.
    resuming = bool(getattr(args, 'resume', False))
    if RETRAIN.exists() and not resuming:
        raise SystemExit('refusing: a retrain directory already exists (use --continue)')
    if resuming and not (RETRAIN / 'diff_retrain.pt').exists():
        raise SystemExit('refusing: --continue but no checkpoint exists')
    trainer_digest = sha256(TRAINER_PATH)
    SOURCES['trainer'] = (TRAINER_PATH, trainer_digest)
    assert_sources_unchanged()
    reading = {'started_utc': _now(), 'gate': json.loads(subprocess.run(
        ['pwsh', '-NoProfile', '-File', 'D:/CodeProjects/dsh-resource-guard/gate.ps1'],
        capture_output=True, text=True, timeout=15).stdout),
        'ram_free_bytes': ram_free_bytes(), 'gpu': gpu_reading(),
        'budget': {'max_minutes': args.max_minutes, 'epochs': args.epochs, 'bs': args.bs, 'seed': args.seed}}
    RETRAIN.mkdir(parents=True, exist_ok=True)
    receipt_name = 'admission.json' if not resuming else f'admission-continue-{int(time.time())}.json'
    (RETRAIN / receipt_name).write_text(json.dumps(reading, indent=2), encoding='utf-8')
    g = reading['gpu']
    if 'error' in g:
        raise SystemExit(f'GPU unavailable: {g}')
    if g['used_mib'] > g['total_mib'] - 6000:
        raise SystemExit(f'not enough free VRAM: {g}')
    if reading['ram_free_bytes'] < 3 * 1024 * MIB:
        raise SystemExit('RAM below 3 GiB')

    frozen = copy_frozen_inputs()
    (RETRAIN / 'frozen-inputs.json').write_text(json.dumps(frozen, indent=2), encoding='utf-8')

    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.85)
    device = 'cuda'

    # The trainer imports `gd.*` relative to its own file location, so the frozen
    # package root must be on sys.path. The frozen import is a deliberate isolation
    # divergence from the pilot runner's leaf-import style: the exact same
    # module set the training host used is required here, not a leaf.
    # `gd/` needs its full package: the trainer imports gd.ldm and gd.regime.
    # Uses the evidence tree's frozen package (same digests the pilot pinned).
    frozen_root = _pr.FROZEN.resolve()
    frozen_gd = frozen_root / 'gd'
    sys.path.insert(0, str(frozen_root))
    import gd  # noqa: E402
    # gd has no __init__.py: it is a namespace package, so resolve it by search path.
    gd_dirs = [Path(p).resolve() for p in list(getattr(gd, '__path__', []))]
    if gd_dirs != [frozen_gd]:
        raise ValueError(f'gd resolved outside the frozen tree: {gd_dirs}')
    spec = importlib.util.spec_from_file_location('_frozen_trainer', frozen_gd / 'ldm_train.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    L = trainer.L
    _pr_ldm = L  # patch target for the residual head

    staged = stage_corpus(RETRAIN / 'corpus')
    frozen['corpus'] = staged
    import gd.regime as _regime
    bindings = point_loaders_at(staged, _regime, L, frozen['targets']['frozen_copy'])
    (RETRAIN / 'loader-bindings.json').write_text(json.dumps(bindings, indent=2), encoding='utf-8')

    latent = np.load(frozen['normalization']['frozen_copy'])
    Z = torch.from_numpy(latent['train'])
    targets = json.loads(Path(frozen['targets']['frozen_copy']).read_text(encoding='utf-8'))
    cond_rows = torch.from_numpy(trainer.build_conditioning(targets)[latent['idx_train']])
    L.set_seed(args.seed)

    # L.CH is the module default (32). The pinned latents are 96 x 6^3 with emb 192,
# so take the geometry from the latent file and the EMA checkpoint metadata, refusing
# on any disagreement rather than defaulting.
    latent_channels = int(latent['train'].shape[1])
    latent_side = int(latent['train'].shape[2])
    prior_meta = torch.load(SOURCES['prior'][0], map_location='cpu', weights_only=True)
    expected = {'ch': int(prior_meta['ch']), 'lat': int(prior_meta['lat']),
                'steps': int(prior_meta['steps']), 'emb': int(prior_meta.get('emb', 128))}
    if (expected['ch'], expected['lat']) != (latent_channels, latent_side):
        raise ValueError(f'latent geometry {latent_channels}x{latent_side} != prior metadata {expected}')
    torch.save({'reference': expected}, RETRAIN / 'architecture-reference.pt')
    net = L.SpatialDiffusion(ch=expected['ch'], cond_dim=5, steps=expected['steps'],
                             emb=expected['emb'], lat=expected['lat'], pred='v').to(device)
    npar = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    batches_per_epoch = max(1, len(range(0, Z.shape[0], args.bs)))
    ckpt = RETRAIN / 'diff_retrain.pt'
    # On continuation the ORIGINAL total is reused. Rebuilding OneCycle with a new
    # --epochs would silently restart the schedule at its peak and retrain the
    # remaining epochs at the wrong learning rate.
    resume_ck = None
    if ckpt.exists():
        resume_ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    planned_epochs = int((resume_ck or {}).get('planned_epochs') or args.epochs)
    total_steps = planned_epochs * batches_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=total_steps, pct_start=0.04)
    ema = trainer.EMA(net, decay=0.999)

    history, ep0 = [], 0
    if ckpt.exists():
        ck = resume_ck
        if int(ck.get('ch', -1)) != expected['ch'] or int(ck.get('lat', -1)) != expected['lat']:
            raise ValueError('resume checkpoint was trained for a different architecture')
        net.load_state_dict(ck['sd'])
        ema.load_shadow(ck['ema'])
        ema.n = int(ck.get('ema_n', 0))
        ep0 = int(ck['epochs'])
        history = list(ck.get('history', []))
        for _ in range(ep0 * batches_per_epoch):
            sched.step()
        print(f'resumed at epoch {ep0}', flush=True)

    deadline = time.time() + args.max_minutes * 60
    stop = 'epochs'
    for ep in range(ep0, planned_epochs):
        if time.time() > deadline:
            stop = f'stopped by {args.max_minutes}-minute budget before epoch {ep + 1}'
            break
        net.train()
        t0 = time.time()
        perm = torch.randperm(Z.shape[0])
        run, nb = 0.0, 0
        for i in range(0, Z.shape[0], args.bs):
            if time.time() > deadline:
                stop = f'stopped by budget inside epoch {ep + 1}'
                break
            sel = perm[i:i + args.bs]
            z0 = Z[sel].to(device)
            c = cond_rows[sel].to(device)
            for ax in (2, 3, 4):
                if torch.rand(()) < 0.5:
                    z0 = torch.flip(z0, dims=[ax])
            k = int(torch.randint(0, 4, ()))
            if k:
                z0 = torch.rot90(z0, k, dims=(2, 3))
            loss = net.loss(z0, c, p_drop=0.15, pred='v')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(net)
            run += float(loss.detach())
            nb += 1
        if nb:
            history.append({'epoch': ep + 1, 'loss': run / nb, 'sec': round(time.time() - t0, 1)})
            print(f'  epoch {ep + 1}/{args.epochs} loss {run / nb:.5f} in {history[-1]["sec"]}s', flush=True)
            torch.save({'sd': {k: v.detach().cpu() for k, v in net.state_dict().items()},
                        'ema': {k: v.detach().cpu() for k, v in ema.state_dict().items()},
                        'ema_n': ema.n, 'epochs': ep + 1, 'pred': 'v', 'n_params': npar,
                        'history': history, 'ch': expected['ch'], 'lat': expected['lat'],
                        'steps': expected['steps'], 'emb': expected['emb'],
                        'planned_epochs': planned_epochs}, ckpt)
        if stop != 'epochs':
            break

    status = {'finished_utc': _now(), 'planned_epochs': planned_epochs, 'completed_epochs': history[-1]['epoch'] if history else 0,
              'stop_reason': stop, 'ema_n': ema.n, 'gpu_after': gpu_reading(),
              'ram_free_after': ram_free_bytes(), 'checkpoint': str(ckpt),
              'checkpoint_sha256': sha256(ckpt) if ckpt.exists() else None}
    (RETRAIN / 'run-status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(json.dumps(status, indent=1))


if __name__ == '__main__':
    main()