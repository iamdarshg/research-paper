"""Pure-stdlib safety tests. These never import Torch or run scientific models."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / 'pilot_safety.py'


class PilotSafetyTests(unittest.TestCase):
    def setUp(self):
        if not MODULE.exists():
            raise AssertionError('missing pilot_safety implementation')
        spec = importlib.util.spec_from_file_location('pilot_safety', MODULE)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def test_frozen_config_and_cpu_environment(self):
        c = self.m.protocol_config()
        # Guidance must be enabled: the prior is trained for CFG and w=1.0 disables it,
        # which is the defect that produced 0.016 % occupancy samples.
        self.assertGreater(c['w'], 1.0)
        self.assertEqual((c['seed'], c['n_steps'], c['s_max'], c['a_floor']), (17, 20, 6.0, 0.01))
        self.assertEqual(c['regimes'], ['endurance_hover', 'dash', 'long_range_cruise'])
        c['seed'] = 18
        self.assertEqual(self.m.protocol_config()['seed'], 17)
        env = self.m.cpu_environment({'CUDA_VISIBLE_DEVICES': '0', 'OMP_NUM_THREADS': '8'})
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
            self.assertEqual(env[k], '1')

    def test_hash_match_mismatch_and_size_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'weights'
            p.write_bytes(b'abc')
            sha = hashlib.sha256(b'abc').hexdigest()
            self.assertEqual(self.m.pin_file(p, sha, 3)['sha256'], sha)
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.m.pin_file(p, '0' * 64, 3)
            with self.assertRaisesRegex(ValueError, 'size'):
                self.m.pin_file(p, sha, 2)

    def test_whitening_rejects_invalid_values_and_shapes(self):
        self.m.validate_whitening([0.0]*96, [1.0]*96, (1,96,1,1,1))
        for mu, sd, shape in [([float('nan')]*96,[1.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[0.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[-1.0]*96,(1,96,1,1,1)),
                              ([0.0]*95,[1.0]*96,(1,96,1,1,1)),
                              ([0.0]*96,[1.0]*96,(1,32,1,1,1))]:
            with self.assertRaises(ValueError):
                self.m.validate_whitening(mu, sd, shape)

    def test_ema_keys_shapes_and_finiteness_have_no_fallback(self):
        good = {'a': {'shape': [2], 'finite': True}}
        self.m.validate_ema(good, good)
        for bad in [{}, {'b': {'shape': [2], 'finite': True}},
                    {'a': {'shape': [3], 'finite': True}},
                    {'a': {'shape': [2], 'finite': False}}]:
            with self.assertRaisesRegex(ValueError, 'EMA'):
                self.m.validate_ema(good, bad)

    def test_exclusive_output_and_live_path_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'release'
            root.mkdir()
            live = Path(td) / 'live'
            live.mkdir()
            out = root / 'pilot_epoch3000_v2'
            self.m.create_output(out, root, live)
            self.assertTrue(out.is_dir())
            with self.assertRaises(FileExistsError):
                self.m.create_output(out, root, live)
            with self.assertRaises(ValueError):
                self.m.create_output(live / 'bad', root, live)
            with self.assertRaises(ValueError):
                self.m.create_output(root.parent / 'bad', root, live)

    def test_receipts_preserve_completed_and_label_unfinished(self):
        records = {'dash': {'status': 'complete', 'output': 'dash.npy'}}
        rows = self.m.finish_cases(records, 'timeout')
        self.assertEqual(rows['dash'], records['dash'])
        self.assertEqual(rows['endurance_hover']['status'], 'null')
        self.assertEqual(rows['endurance_hover']['reason'], 'timeout')
        self.assertNotIn('endurance_hover', records)

    def test_memory_probe_reads_owned_process(self):
        self.assertGreater(self.m.working_set_bytes(__import__('os').getpid()), 0)

    def test_watchdog_timeout_kills_only_owned_child(self):
        other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(20)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            result = self.m.run_owned([sys.executable, '-c', 'import time;time.sleep(20)'], timeout_s=0.25, memory_bytes=128*1024**2)
            self.assertEqual(result['status'], 'timeout')
            self.assertIsNotNone(result['returncode'])
            self.assertIsNone(other.poll(), 'watchdog disturbed an unrelated process')
        finally:
            other.kill()
            other.wait(timeout=3)

    def test_watchdog_memory_limit_and_nonzero_exit(self):
        result = self.m.run_owned([sys.executable, '-c', 'import time;time.sleep(2)'], timeout_s=3, memory_bytes=1)
        self.assertEqual(result['status'], 'memory_limit')
        result = self.m.run_owned([sys.executable, '-c', 'raise SystemExit(7)'], timeout_s=3, memory_bytes=128*1024**2)
        self.assertEqual((result['status'], result['returncode']), ('failed', 7))

    def test_watchdog_output_budget_stops_owned_writer(self):
        with tempfile.TemporaryDirectory() as td:
            result=self.m.run_owned([sys.executable,'-c','import sys,time;sys.stdout.write("x"*16384);sys.stdout.flush();time.sleep(2)'],timeout_s=3,memory_bytes=128*1024**2,log_dir=Path(td),output_bytes=1024)
            self.assertEqual(result['status'],'output_limit')

    def test_output_size_handles_disappearing_atomic_tempfile(self):
        from unittest.mock import Mock
        vanished=Mock();vanished.stat.side_effect=FileNotFoundError('renamed temp')
        folder=Mock();folder.iterdir.return_value=[vanished]
        self.assertEqual(self.m.directory_size(folder),0)

    def test_watchdog_success_and_no_retry(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'once'
            code = 'from pathlib import Path; p=Path(' + repr(str(p)) + '); p.open("x").write("once")'
            result = self.m.run_owned([sys.executable, '-c', code], timeout_s=3, memory_bytes=128*1024**2)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(p.read_text(), 'once')
            self.assertEqual(result['launches'], 1)


if __name__ == '__main__':
    unittest.main()
