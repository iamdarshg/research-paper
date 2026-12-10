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
    'fastrun-arm/cfd-generated': 'the one fluid evaluation of generated geometry: 6 generated vs 6 real, '
                                 'D3Q27 LBM, effective Reynolds 277, convergence and claim-bearing flags false',
    'pilot_epoch3000_v2': 'development diagnostics from the 3,000-epoch pilot: guidance (CFG) strength sweep, '
                          'decode-space diagnostic, and the recorded acceptance gates',
}
# Discovered, not hand-listed: a hand-maintained list silently fell 12 scripts
# behind, including the ones behind the CFD run and the claim audit.
SCRIPTS = sorted(p.name for p in HERE.glob('*.py'))


def sha256(path: Path) -> str:
    """Hash the canonical (LF) form, not the platform form.

    Text files written on Windows carry CRLF while git stores LF per
    .gitattributes, so a byte-exact hash differs between a working tree and a fresh
    clone. Normalising line endings makes the pin checkout-independent; binary
    artefacts (*.pt, *.npy) have no CRLF sequences in practice and are hashed as-is.
    """
    data = path.read_bytes()
    if path.suffix not in {'.pt', '.pth', '.ckpt', '.npy', '.npz', '.pdf'}:
        data = data.replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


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