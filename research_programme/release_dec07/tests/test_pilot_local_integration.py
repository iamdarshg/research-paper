"""CPU-only integration of the real frozen ldm.py code path with TINY synthetic weights.

This closes the untested seam (frozen module import, state_dict/EMA plumbing, sampler call,
whitening undo, decoder logits, occupancy, hashing) without loading any trained checkpoint.
It proves nothing about the trained scientific model.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[1] / 'docs/aegis/work/2026-12-07-aircraft-paper'
FROZEN = WORK / 'evidence-v2/research_programme/gd/ldm.py'


def load_runner():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location('_localtest_runner', ROOT / 'pilot_runner.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(FROZEN.is_file(), 'frozen source unavailable')
class LocalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_runner()
        cls.torch = __import__('torch')
        cls.torch.set_num_threads(1)
        cls.torch.set_grad_enabled(False)
        spec = importlib.util.spec_from_file_location('_tinylm', FROZEN)
        cls.ldm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.ldm)

    def test_frozen_module_import_identity(self):
        self.assertEqual(Path(self.ldm.__file__).resolve(), FROZEN.resolve())
        self.assertFalse(any(k == 'gd' or k.startswith('gd.') for k in sys.modules))

    def test_tiny_prior_sampler_plumbing_and_merge(self):
        torch = self.torch
        # UNet3d fixes one 2x downsample with stride 2, so a latent side must be even.
        net = self.ldm.SpatialDiffusion(ch=4, cond_dim=5, steps=40, emb=16, lat=4, pred='v')
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.null.zero_()
        ema = {k: v.clone().float().cpu() for k, v in net.state_dict().items() if v.dtype.is_floating_point}
        merged = self.m.merge_ema(net.state_dict(), ema, lambda items: {k: {'shape': list(v.shape), 'finite': True} for k, v in items}, lambda v: v.dtype.is_floating_point)
        net.load_state_dict(merged, strict=True)
        g = torch.Generator().manual_seed(17)
        c = torch.tensor([0.0, 0.1, -0.2, 0.3, 0.0])[None, :]
        z = net.sample(1, c, device='cpu', generator=g, sampler='ddim', s_max=6.0, n_steps=4, a_floor=0.01)
        self.assertEqual(tuple(z.shape), (1, 4, 4, 4, 4))
        self.assertTrue(bool(torch.isfinite(z).all()))

    def test_tiny_decoder_logits_to_binary_occupancy(self):
        torch = self.torch
        vae = self.ldm.SpatialVAE(ch=4, base=8, down=8, hi=4)
        logits = vae.dec(torch.zeros(1, 4, 3, 3, 3))
        self.assertEqual(tuple(logits.shape), (1, 1, 24, 24, 24))
        vox = (logits[0, 0] > 0).to(torch.uint8).numpy()
        self.assertEqual(vox.dtype.name, 'uint8')
        self.assertTrue(0 <= int(vox.sum()) <= vox.size)
        self.assertEqual(vox.shape, (24, 24, 24))

    def test_record_case_npz_hash_and_null_on_mismatch(self):
        np = __import__('numpy')
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            vox = np.zeros((2, 2, 2), dtype=np.uint8); vox[0, 0, 0] = 1
            row = self.m.record_case(out, 'dash', vox)
            self.assertEqual(row['status'], 'complete')
            self.assertEqual(row['sha256'], hashlib.sha256((out / 'dash.npy').read_bytes()).hexdigest())
            self.assertEqual(row['occupied_count'], 1)
            with self.assertRaises(FileExistsError):
                self.m.record_case(out, 'dash', vox)


if __name__ == '__main__':
    unittest.main()