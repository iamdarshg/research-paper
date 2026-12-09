"""Runner orchestration tests with tiny ZIPs and injected sampling; no Torch."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class RunnerTests(unittest.TestCase):
    def setUp(self):
        p = ROOT / 'pilot_runner.py'
        if not p.exists():
            raise AssertionError('missing pilot_runner implementation')
        spec = importlib.util.spec_from_file_location('pilot_runner', p)
        self.m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.m)

    def archive(self, path, sd=1.0, shape=(1,96,1,1,1), bad_dtype=False):
        def npy(value):
            h = repr({'descr': '<i4' if bad_dtype else '<f4', 'fortran_order': False, 'shape': shape}).encode() + b'\n'
            return b'\x93NUMPY\x01\x00' + struct.pack('<H',len(h)) + h + struct.pack('<96f',*([value]*96))
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('mu.npy',npy(0.0)); z.writestr('sd.npy',npy(sd))

    def test_small_whitening_reads_only_expected_entries(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.npz'; self.archive(p)
            mu,sd=self.m.read_whitening(p)
            self.assertEqual((len(mu),len(sd)),(96,96))
            self.assertEqual(sd,[1.0]*96)
            for kwargs in [{'sd':0.0},{'sd':float('inf')},{'shape':(1,32,1,1,1)},{'bad_dtype':True}]:
                self.archive(p,**kwargs)
                with self.assertRaises(ValueError): self.m.read_whitening(p)

    def test_whitening_refuses_zip_bomb_header(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.npz'
            with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr('mu.npy',b'x'*70000);z.writestr('sd.npy',b'x')
            with self.assertRaisesRegex(ValueError,'cap'): self.m.read_whitening(p)

    def test_cases_fixed_order_and_nulls_without_retry(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td); calls=[]
            def sample(regime):
                calls.append(regime)
                if regime=='dash':raise RuntimeError('injected failure')
                return {'status':'complete','output':'example.npy','occupancy':0.0}
            code=self.m.execute_cases(out,sample)
            self.assertNotEqual(code,0)
            self.assertEqual(calls,['endurance_hover','dash'])
            r=json.loads((out/'cases.json').read_text())
            self.assertEqual(r['endurance_hover']['status'],'complete')
            self.assertEqual(r['dash']['status'],'null')
            self.assertEqual(r['long_range_cruise']['status'],'null')
            self.assertIn('injected failure',r['dash']['reason'])

    def test_preflight_is_required_before_case_execution(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td); called=[]
            self.assertRaises(ValueError,self.m.require_preflight,out)
            self.assertEqual(called,[])

    def test_admission_rejects_pressure_and_insufficient_memory(self):
        for gate,free in [({'newHeavyJobs':0},5*1024**3),({'newHeavyJobs':1},3*1024**3)]:
            with self.assertRaises(ValueError):self.m.validate_admission(gate,free)
        self.m.validate_admission({'newHeavyJobs':1},5*1024**3)

    def test_child_source_check_uses_stat_without_third_payload_hash(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x';p.write_bytes(b'abc');st=p.stat()
            pins={'x':{'path':str(p),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}}
            self.m.require_stable_sources(pins)
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):self.m.require_stable_sources(pins)

    def test_projection_sheet_includes_failures_and_fixed_order(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            projections={'endurance_hover': [[[True,False],[False,False]]]*3}
            rows={'endurance_hover':{'status':'complete'},'dash':{'status':'null'},'long_range_cruise':{'status':'null'}}
            self.m.write_projection_sheet(out,projections,rows)
            svg=(out/'projections.svg').read_text()
            self.assertLess(svg.index('endurance_hover'),svg.index('dash'))
            self.assertLess(svg.index('dash'),svg.index('long_range_cruise'))
            self.assertIn('no completed output',svg)
            self.assertIn('voxel axes',svg)

    def test_ema_merge_requires_floating_buffers_not_only_parameters(self):
        state={'weight':{'shape':[2],'finite':True,'floating':True},'ab':{'shape':[500],'finite':True,'floating':True},'counter':{'shape':[],'finite':True,'floating':False}}
        ema={k:v for k,v in state.items() if v['floating']}
        merged=self.m.merge_ema(state,ema,lambda items:{k:v for k,v in items},lambda v:v['floating'])
        self.assertEqual(set(merged),set(state))
        with self.assertRaisesRegex(ValueError,'EMA'):
            self.m.merge_ema(state,{'weight':ema['weight']},lambda items:{k:v for k,v in items},lambda v:v['floating'])

    def test_null_case_cannot_render_a_success_panel(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            self.m.write_projection_sheet(out,{'dash':[[[True]]]*3},{'dash':{'status':'null'}})
            svg=(out/'projections.svg').read_text()
            self.assertNotIn('fill="#222"',svg)
            self.assertIn('no completed output',svg)

    def test_parent_emits_terminal_on_watchdog_and_postprocess_errors(self):
        from unittest.mock import patch
        for mode in ['watchdog_error','bad_cases']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                release=Path(td)/'release';release.mkdir();out=release/'pilot'
                def fake_draft():
                    try:self.m.free_memory()
                    except Exception:pass
                    return {'status':'admitted','gate':{'newHeavyJobs':1,'tier':'normal'},'free_bytes':5*1024**3}
                def run(*args,**kwargs):
                    if mode=='watchdog_error':raise RuntimeError('injected watchdog exception')
                    (out/'cases.json').write_text('not JSON')
                    return {'status':'complete','returncode':0}
                with patch.object(self.m,'OUT',out),patch.object(self.m,'HERE',release),patch.object(self.m,'admission_draft',side_effect=fake_draft),patch.object(self.m,'pin_sources',return_value={}),patch.object(self.m,'read_whitening',return_value=([0]*96,[1]*96)),patch.object(self.m,'free_memory',side_effect=OSError('probe unavailable')),patch.object(self.m.safety,'run_owned',side_effect=run):
                    code=self.m.parent_main()
                self.assertEqual(code,1)
                terminal=json.loads((out/'terminal.json').read_text())
                self.assertNotEqual(terminal['status'],'complete')
                self.assertEqual(terminal['cases']['dash']['status'],'null')
                self.assertIn('memory_probe_error',terminal)

    def test_admission_records_competition_and_vmmem(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            row=self.m.record_admission({'gate':{'newHeavyJobs':1,'tier':'normal'},'free_bytes':5*1024**3},[{'name':'node','pid':1,'rss':900}],{'pid':2,'rss':500},out)
            self.assertEqual(row['top_processes'][0]['name'],'node')
            self.assertEqual(row['vmmem'],{'pid':2,'rss':500})
            self.assertEqual((row['gate_tier'],row['new_heavy_jobs']),('normal',1))
            row=self.m.record_admission({'gate':{'newHeavyJobs':0,'tier':'pressure'},'free_bytes':5*1024**3},[],None,out)
            self.assertIsNone(row['vmmem'])
            self.assertEqual(row['gate_tier'],'pressure')

    def test_pre_admission_refusal_emits_queued_receipt_without_output_dir(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);release=root/'release';release.mkdir();draft=release/'draft.json'
            rel={'status':'denied','free_bytes':3*1024**3,'minimum_free_bytes':4*1024**3,'reason':'below 4 GiB'}
            with patch.object(self.m,'admission_draft',return_value=rel),patch.object(self.m,'HERE',release),patch.object(self.m,'OUT',(release/'pilot').resolve()):
                code=self.m.parent_main()
            self.assertEqual(code,2)
            self.assertFalse((release/'pilot').exists(),'output must not be reserved on refusal')
            payload=json.loads((release/'pilot_admission-queued.json').read_text())
            self.assertEqual((payload['status'],payload['free_bytes']),('denied',3*1024**3))
            self.assertEqual(payload['minimum_free_bytes'],4*1024**3)

    def test_total_memory_and_user_budget_thresholds(self):
        GIB = 1024**3
        # User-set final cap (amendment 2): reported 4 GiB, launch at 4 GiB, child watchdog 4 GiB.
        tw = self.m.memory_thresholds(24 * GIB)
        self.assertEqual(tw['pilot_memory_bytes'], 4 * GIB)
        self.assertEqual(tw['launch_threshold_bytes'], 4 * GIB)
        self.assertEqual(tw['user_budget_usable_bytes'], int(24 * GIB * 0.75))
        # The 75%-of-cap rule would give 3 GiB usable, below the explicit 4 GiB request,
        # so the amendment records that the 4 GiB request governs.
        self.assertEqual(tw['user_budget_bytes'], 4 * GIB)
        # Launch threshold may never be smaller than the child's own watchdog cap.
        self.assertGreaterEqual(tw['launch_threshold_bytes'], tw['pilot_memory_bytes'])
        # A host total is always bytes, never a lossy kB conversion.
        self.assertEqual(self.m.total_memory_size(), 24333932 * 1024)
        self.m.validate_admission({'newHeavyJobs': 1}, 4 * GIB)
        with self.assertRaises(ValueError):
            self.m.validate_admission({'newHeavyJobs': 1}, 4 * GIB - 1)
        with self.assertRaises(ValueError):
            self.m.validate_admission({'newHeavyJobs': 0}, 8 * GIB)
        # A wrongly configured threshold that is below the cap is refused outright.
        bad = dict(tw, launch_threshold_bytes=3 * GIB)
        with self.assertRaises(ValueError):
            self.m.validate_admission({'newHeavyJobs': 1}, 8 * GIB, bad)

    def test_admission_draft_and_free_memory_are_callable_on_windows(self):
        import os, sys
        if os.name != 'nt':
            self.skipTest('Windows-only memory probe')
        # Must not raise NameError/OSError on a live probe.
        free = self.m.free_memory()
        self.assertGreater(free, 0)
        self.assertGreater(self.m.configured_total_memory_bytes(), 0)
        draft = self.m.admission_draft()
        self.assertIn(draft['status'], ('admitted', 'denied'))
        self.assertIn('pilot_memory_bytes', draft)
        self.assertEqual(draft['pilot_memory_bytes'], 4 * 1024**3)

    def test_repeated_pre_admission_refusal_cannot_overwrite_queued_receipt(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            release=Path(td);rel={'status':'denied','free_bytes':1,'minimum_free_bytes':4*1024**3}
            with patch.object(self.m,'admission_draft',return_value=rel),patch.object(self.m,'HERE',release):
                self.assertEqual(self.m.parent_main(),2)
                self.assertEqual(self.m.parent_main(),2)
            history=json.loads((release/'pilot_admission-queued.json').read_text())
            self.assertEqual(history['attempts'],2)

    def test_parent_result_never_upgrades_failed_child(self):
        result=self.m.combine_result({'status':'timeout','returncode':1},{'dash':{'status':'complete'}})
        self.assertEqual(result['status'],'timeout')
        self.assertEqual(result['cases']['long_range_cruise']['status'],'null')
        self.assertNotEqual(result['returncode'],0)


if __name__=='__main__': unittest.main()
