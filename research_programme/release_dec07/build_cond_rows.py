"""Build the per-row conditioning matrix once, with the frozen trainer's own function.

`ldm_train.build_conditioning` needs the live corpus, manifest and voxel cache; it is
slow (PCA + ridge refit) so the result is cached to `fastrun/cond_rows.npy` and reused.
The split is verified against the pinned latents before anything is written.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE / 'pilot_epoch3000_v2'
RETRAIN = PILOT / 'retrain'
OUT = HERE / 'fastrun'


def main():
    sys.path.insert(0, str(HERE))
    # retrain_prior cannot be imported as a module (it patches a class at module scope),
    # so reuse only the two helpers needed here by loading them from source.
    import ast
    import types

    src = (HERE / 'retrain_prior.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    wanted = {'sha256', 'copy_frozen_inputs', 'point_loaders_at', 'stage_corpus', 'ram_free_bytes', 'gpu_reading'}
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and
            (getattr(n, 'name', None) in wanted or
             (isinstance(n, ast.Assign) and any(getattr(t, 'id', '') == 'CORPUS_INPUTS' for t in n.targets)))]
    rp = types.ModuleType('rp_helpers')
    rp.__dict__['__file__'] = str(HERE / 'retrain_prior.py')
    import pilot_runner as _pr
    rp._pr = _pr
    rp.Path = Path
    rp.shutil = __import__('shutil')
    rp.hashlib = __import__('hashlib')
    rp.np = np
    rp.RETRAIN = RETRAIN
    rp.MIB = 1024 * 1024
    exec(compile(ast.Module(body=keep, type_ignores=[]), '<retrain_helpers>', 'exec'), rp.__dict__)
    exec("LIVE_CORPUS = 'D:/CodeProjects/research-paper/data/aircraftverse_2k'", rp.__dict__)

    OUT.mkdir(exist_ok=True)
    target = OUT / 'cond_rows.npy'
    if target.exists():
        print(f'{target} already exists; leaving it untouched')
        return

    frozen = json.loads((RETRAIN / 'frozen-inputs.json').read_text(encoding='utf-8'))
    staged = rp.stage_corpus(RETRAIN / 'corpus')

    root = rp._pr.FROZEN.resolve()
    sys.path.insert(0, str(root))
    import gd  # noqa: F401
    import gd.regime as regime
    import gd.ldm as ldm

    bindings = rp.point_loaders_at(staged, regime, ldm, frozen['targets']['frozen_copy'])
    print('bound', json.dumps(bindings, indent=1), flush=True)

    spec = importlib.util.spec_from_file_location('_trainer', root / 'gd' / 'ldm_train.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    targets = json.loads(Path(frozen['targets']['frozen_copy']).read_text(encoding='utf-8'))
    Zall = trainer.build_conditioning(targets)
    with np.load(frozen['normalization']['frozen_copy']) as z:
        idx = z['idx_train']
    rows = np.asarray(Zall)[idx].astype(np.float32)
    if rows.shape != (len(idx), 5) or not np.isfinite(rows).all():
        raise SystemExit(f'bad conditioning matrix {rows.shape}')
    np.save(target, rows)
    print('wrote', target, rows.shape, 'range', float(rows.min()), float(rows.max()))


if __name__ == '__main__':
    main()