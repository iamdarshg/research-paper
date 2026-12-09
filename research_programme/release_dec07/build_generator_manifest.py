"""Build a reproducible manifest of the generator runs.

Hashes every checkpoint, loss history and result record, and binds each run to the
scripts that produced it. Written to research_programme/release_dec07/generator-manifest.json.
Read-only: opens files for hashing only.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {
    'fastrun': 'early conditional runs, superseded (conditioning dropped after mode cycling)',
    'fastrun-uncond': 'unconditional, dihedral augmentation OFF, 2,650 epochs, loss 1.063 -> 0.249; '
                      'held-out validation recorded at epoch 2,437 (V1/V3/V4 pass, V2 connectivity fails). '
                      'The bf16-augmentation A/B runs are named in the main text by their loss floors '
                      '(0.723 vs 0.399), not by directory.',
    'fastrun-conn': 'x0 smoothness regulariser, stopped at 538 epochs (produced filaments; refuted)',
    'fastrun-arm': 'arm-count conditioning, 4,840 epochs, loss 1.063 -> 0.227; steering-test.json',
}
SCRIPTS = [
    'fast_prior.py', 'train_fast_prior.py', 'render_fast_validation.py',
    'validate_fast_prior.py', 'test_steering.py', 'build_arm_labels.py',
    'build_cond_rows.py', 'evaluate_retrain.py', 'diag_decode_space.py',
    'connectivity_n40.py', 'aircraft_likeness.py', 'aircraft_likeness_aligned.py', 'compile_and_verify.py',
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = {'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'runs': {}, 'scripts': {}}
    for name, purpose in RUNS.items():
        d = HERE / name
        if not d.exists():
            manifest['runs'][name] = {'present': False, 'purpose': purpose}
            continue
        entry = {'present': True, 'purpose': purpose, 'files': {}}
        for f in sorted(d.iterdir()):
            if f.name.endswith(('.png',)):
                continue
            if f.is_file() and f.stat().st_size < 400 * 1024 * 1024:
                entry['files'][f.name] = {'bytes': f.stat().st_size, 'sha256': sha256(f)}
        ck = d / 'fast_prior.pt'
        if ck.exists():
            try:
                import torch
                import io
                c = torch.load(io.BytesIO(ck.read_bytes()), map_location='cpu', weights_only=False)
                entry['checkpoint_meta'] = {'epoch': int(c['epoch']), 'n_params': int(c['n_params']),
                                            'last_loss': float(c['history'][-1]['loss'])}
            except Exception as exc:  # noqa: BLE001
                entry['checkpoint_meta'] = {'error': str(exc)}
        manifest['runs'][name] = entry
    for s in SCRIPTS:
        p = HERE / s
        if p.exists():
            manifest['scripts'][s] = sha256(p)
    out = HERE / 'generator-manifest.json'
    out.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k: (v.get('checkpoint_meta') if v.get('present') else 'missing')
                      for k, v in manifest['runs'].items()}, indent=1))
    print('wrote', out, out.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()