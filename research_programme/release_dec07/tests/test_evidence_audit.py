"""Small synthetic tests: no training, CFD, Torch or external data required."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import pickle
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "evidence_audit.py"
if MODULE.exists():
    spec = importlib.util.spec_from_file_location("evidence_audit", MODULE)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
else:
    audit = None


def npy_bytes(shape, descr="<i8", payload=b""):
    header = repr({"descr": descr, "fortran_order": False, "shape": shape}) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("ascii") + payload


def cfd_fixture():
    cases, diagnostics = [], []
    for source, cd, area in (("cond", 0.2, 10.0), ("uncond", 0.4, 2.0)):
        for index in range(4):
            for seed in range(3):
                ident = f"{source}/dash#{index}"
                cases.append({"id": ident, "source": source, "regime_tag": "dash", "grid": 48,
                              "seed": seed, "cd": cd, "cl": 0.0, "error": None})
                diagnostics.append({"id": ident, "grid": 48, "seed": seed,
                                    "projected_area_lattice": area, "reynolds_turbulent": 410.0})
    return {"cases": cases, "diagnostics": diagnostics}


def assert_no_literal_latex_commands(text):
    """PDF extraction must not contain command words that were emitted as body text."""
    for token in ('footnote', 'textbf{', 'emph{', 'caption{', 'ref{', 'cite{'):
        if token in text:
            raise AssertionError(f'literal LaTeX token leaked into rendered text: {token!r}')


class EvidenceAuditTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(audit, "The reproducible read-only evidence audit is not implemented")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_upstream_anchor_joins_internal_identity_not_folder_label(self):
        self.assertTrue(callable(getattr(audit, "summarize_upstream_anchors", None)),
                        "The design-identity anchor analysis is missing")
        local = [{"source_id": "design_14", "design_spec": {"name": "actual-A"}, "performance": {"Mass": 5.0}}]
        upstream = [{"folder": "design_1", "design_spec": {"name": "actual-A"}, "performance": {"Mass": 5.0}},
                    {"folder": "design_14", "design_spec": {"name": "actual-B"}, "performance": {"Mass": 99.0}}]
        result = audit.summarize_upstream_anchors(local, upstream)
        self.assertEqual(result["unique_matched_designs"], 1)
        self.assertEqual(result["folder_name_collisions"], 1)
        self.assertEqual(result["numeric_fields_equal"], 1)

    def test_upstream_aliases_do_not_inflate_independent_design_count(self):
        self.assertTrue(callable(getattr(audit, "summarize_upstream_anchors", None)),
                        "The design-identity anchor analysis is missing")
        local = [{"source_id": "local", "design_spec": {"name": "A"}, "performance": {"Mass": 5.0}}]
        upstream = [{"folder": name, "design_spec": {"name": "A"}, "performance": {"Mass": 5.0}}
                    for name in ("example-1", "example-2")]
        result = audit.summarize_upstream_anchors(local, upstream)
        self.assertEqual(result["unique_matched_designs"], 1)
        self.assertEqual(result["matched_pair_rows"], 2)
        self.assertEqual(result["numeric_fields_compared"], 1)

    def test_matched_identity_label_mismatch_is_retained(self):
        self.assertTrue(callable(getattr(audit, "summarize_upstream_anchors", None)),
                        "The design-identity anchor analysis is missing")
        local = [{"source_id": "local", "design_spec": {"name": "A"}, "performance": {"Mass": 5.0}}]
        upstream = [{"folder": "example", "design_spec": {"name": "A"}, "performance": {"Mass": 7.0}}]
        result = audit.summarize_upstream_anchors(local, upstream)
        self.assertEqual(result["numeric_fields_equal"], 0)
        self.assertEqual(result["numeric_fields_compared"], 1)
        self.assertEqual(result["matches"][0]["fields"]["Mass"]["upstream"], 7.0)

    def test_conflicting_upstream_identity_is_rejected(self):
        self.assertTrue(callable(getattr(audit, "summarize_upstream_anchors", None)),
                        "The design-identity anchor analysis is missing")
        local = [{"source_id": "local", "design_spec": {"name": "A"}, "performance": {"Mass": 5.0}}]
        upstream = [{"folder": name, "design_spec": {"name": "A"}, "performance": {"Mass": mass}}
                    for name, mass in (("example-1", 5.0), ("example-2", 7.0))]
        with self.assertRaisesRegex(ValueError, "conflicting upstream identity"):
            audit.summarize_upstream_anchors(local, upstream)

    def test_anchor_latex_numbers_come_from_analysis_not_literals(self):
        self.assertTrue(callable(getattr(audit, "render_anchor_macros", None)),
                        "The source-derived anchor macro renderer is missing")
        text = audit.render_anchor_macros({"unique_matched_designs": 2, "numeric_fields_compared": 5,
                                          "numeric_fields_equal": 4})
        self.assertIn(r"\newcommand{\AnchorDesigns}{2}", text)
        self.assertIn(r"\newcommand{\AnchorFields}{5}", text)
        self.assertIn(r"\newcommand{\AnchorEqualFields}{4}", text)
        self.assertNotIn("96", text)

    def test_solver_repeats_do_not_inflate_geometry_count(self):
        result = audit.summarize_cfd(cfd_fixture())
        self.assertEqual(result["regimes"]["dash"]["cond"]["unique_geometries"], 4)
        self.assertEqual(result["regimes"]["dash"]["cond"]["solver_rows"], 12)
        self.assertEqual(result["geometry_grid_groups"], 8)

    def test_drag_area_can_reverse_coefficient_direction(self):
        result = audit.summarize_cfd(cfd_fixture())["regimes"]["dash"]
        self.assertAlmostEqual(result["relative_median_cd_change"], -0.5)
        self.assertAlmostEqual(result["relative_median_cd_area_change"], 1.5)

    def test_mixed_generated_grids_are_not_pooled_into_one_effect(self):
        data = cfd_fixture()
        extra = dict(data["cases"][0], grid=32)
        data["cases"].append(extra)
        with self.assertRaisesRegex(ValueError, "multiple generated grids"):
            audit.summarize_cfd(data)

    def test_unknown_source_is_not_silently_excluded(self):
        data = cfd_fixture()
        data["cases"][0]["source"] = "unrecognized"
        with self.assertRaisesRegex(ValueError, "unknown CFD source"):
            audit.summarize_cfd(data)

    def test_null_coefficient_requires_failure_reason(self):
        data = cfd_fixture()
        data["cases"][0]["cd"] = None
        with self.assertRaisesRegex(ValueError, "null coefficient needs a reason"):
            audit.summarize_cfd(data)

    def test_duplicate_case_identity_is_rejected(self):
        data = cfd_fixture()
        data["cases"].append(dict(data["cases"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate case"):
            audit.summarize_cfd(data)

    def test_nonfinite_coefficient_is_rejected(self):
        data = cfd_fixture()
        data["cases"][0]["cd"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            audit.summarize_cfd(data)

    def test_null_case_is_counted_not_silently_dropped(self):
        data = cfd_fixture()
        for row in data["cases"][:3]:
            row["cd"], row["error"] = None, "failed solver"
        result = audit.summarize_cfd(data)
        self.assertEqual(result["null_case_rows"], 3)
        self.assertEqual(result["regimes"]["dash"]["cond"]["unique_geometries"], 4)
        self.assertEqual(result["regimes"]["dash"]["cond"]["geometries_with_cd"], 3)

    def test_missing_area_is_not_invented(self):
        data = cfd_fixture()
        data["diagnostics"] = []
        arm = audit.summarize_cfd(data)["regimes"]["dash"]["cond"]
        self.assertIsNone(arm["median_cd_times_area_cells"])
        self.assertEqual(arm["geometries_missing_area"], 4)

    def test_manifest_detects_source_content_mutation(self):
        source = self.root / "input.json"
        source.write_text("original", encoding="utf-8")
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({"records": [{"snapshot": str(source), "status": "pinned-copy",
            "sha256": hashlib.sha256(b"original").hexdigest()}]}))
        self.assertEqual(audit.verify_copied_manifest(manifest), 1)
        source.write_text("mutated", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.verify_copied_manifest(manifest)

    def test_snapshot_path_escape_is_rejected(self):
        child = self.root / "snap"
        child.mkdir()
        outside = self.root / "outside.txt"
        outside.write_text("data")
        manifest = child / "manifest.json"
        manifest.write_text(json.dumps({"records": [{"snapshot": str(outside), "status": "pinned-copy",
            "sha256": hashlib.sha256(b"data").hexdigest()}]}))
        with self.assertRaisesRegex(ValueError, "outside snapshot"):
            audit.verify_copied_manifest(manifest)

    def test_npy_integer_split_reader_and_intersections(self):
        path = self.root / "split.npy"
        path.write_bytes(npy_bytes((3,), payload=struct.pack("<3q", 1, 5, 8)))
        self.assertEqual(audit.read_integer_split(path), {1, 5, 8})
        result = audit.summarize_splits({"split_train": {0, 1}, "split_val": {2, 3},
            "split_train_48": {0, 2}, "split_val_48": {1, 3}})
        self.assertEqual(result["spatial_val_in_old_train"], 1)
        self.assertEqual(result["old_val_in_spatial_train"], 1)

    def test_split_reader_refuses_pickle_and_duplicate_indices(self):
        path = self.root / "split.npy"
        path.write_bytes(npy_bytes((1,), "|O", b"do not unpickle"))
        with self.assertRaisesRegex(ValueError, "integer"):
            audit.read_integer_split(path)
        path.write_bytes(npy_bytes((2,), payload=struct.pack("<2q", 1, 1)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit.read_integer_split(path)

    def test_archive_inspection_reads_headers_without_array_payload(self):
        path = self.root / "samples.npz"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("w1/dash.npy", npy_bytes((192, 48, 48, 48), "|u1", b"payload deliberately absent"))
        info = audit.inspect_npz_headers(path)
        self.assertEqual(info[0]["shape"], [192, 48, 48, 48])
        self.assertEqual(info[0]["key"], "w1/dash")

    def test_pickle_opcode_inspection_does_not_execute_reduce(self):
        class Dangerous:
            def __reduce__(self):
                return (eval, ("1/0",))
        path = self.root / "checkpoint.pt"
        payload = pickle.dumps({"epochs": 200, "ch": 96, "danger": Dangerous()}, protocol=2)
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("archive/data.pkl", payload)
        info = audit.inspect_checkpoint_literals(path)
        self.assertEqual(info["scalar_literals"]["epochs"], [200])
        self.assertEqual(info["scalar_literals"]["ch"], [96])

    def test_release_command_reproduces_pinned_inputs_and_refuses_overwrite(self):
        self.assertTrue(callable(getattr(audit, "run_release_audit", None)),
                        "The user-facing reproducible release command is missing")
        base = self.root / "evidence"
        snapshot = base / "evidence-v2"
        data = snapshot / "research_programme" / "data"
        data.mkdir(parents=True)
        files = []
        case_file = data / "aero_score.json"
        case_file.write_text(json.dumps(cfd_fixture()))
        files.append(case_file)
        splits = {"split_train": [0, 1], "split_val": [2, 3],
                  "split_train_48": [0, 2], "split_val_48": [1, 3]}
        for name, values in splits.items():
            path = data / (name + ".npy")
            path.write_bytes(npy_bytes((len(values),), payload=struct.pack("<2q", *values)))
            files.append(path)
        records = [{"snapshot": str(p), "relativePath": p.relative_to(snapshot).as_posix(),
                    "status": "pinned-copy", "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
        (snapshot / "manifest.json").write_text(json.dumps({"records": records}))
        output = self.root / "generated"
        audit.run_release_audit(base, output)
        result = json.loads((output / "analysis.json").read_text())
        self.assertEqual(result["verified_copied_inputs"], 5)
        self.assertEqual(result["splits"]["spatial_val_in_old_train"], 1)
        self.assertEqual(result["cfd"]["regimes"]["dash"]["cond"]["unique_geometries"], 4)
        self.assertIn("4 / 4", (output / "cfd_table.tex").read_text())
        with self.assertRaisesRegex(ValueError, "output already exists"):
            audit.run_release_audit(base, output)
        with self.assertRaisesRegex(ValueError, "output must be outside frozen evidence"):
            audit.run_release_audit(base, snapshot / "new-output")
        self.assertFalse((snapshot / "new-output").exists())
        original = (output / "analysis.json").read_bytes()
        case_file.write_text("mutated")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.run_release_audit(base, self.root / "second-output")
        self.assertEqual((output / "analysis.json").read_bytes(), original)
        self.assertFalse((self.root / "second-output").exists())

    def test_generated_latex_uses_unique_counts_and_computed_values(self):
        text = audit.render_cfd_table(audit.summarize_cfd(cfd_fixture()))
        self.assertIn("4 / 4", text)
        self.assertIn("-50.00", text)
        self.assertIn("+150.00", text)
        self.assertNotIn("12 / 12", text)




class RelocatedEvidenceTests(unittest.TestCase):
    def test_frozen_windows_manifest_uses_only_staged_hashed_copy(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            for name in ("evidence-v2", "evidence-addendum-v1"):
                with self.subTest(snapshot=name):
                    root = Path(directory) / name
                    root.mkdir()
                    data = root / "record.json"
                    data.write_bytes(b'{"sample": 1}')
                    relative_path = "record.json"
                    captured_path = str(audit._CAPTURE_ROOT / name / relative_path)
                    record = {"relativePath": relative_path, "snapshot": captured_path,
                              "sha256": hashlib.sha256(data.read_bytes()).hexdigest()}
                    raw = json.dumps({"records": [record]}, indent=2).encode().replace(b"\n", b"\r\n")
                    manifest = root / "manifest.json"
                    manifest.write_bytes(raw)
                    pin = hashlib.sha256(raw).hexdigest()
                    with self.assertRaisesRegex(ValueError, "outside snapshot"):
                        audit.verify_copied_manifest(manifest)
                    with patch.dict(audit._CAPTURE_MANIFESTS, {name: pin}):
                        self.assertEqual(audit.verify_copied_manifest(manifest), 1)
                        manifest.write_bytes(raw.replace(b"\r\n", b"\n"))
                        with self.assertRaisesRegex(ValueError, "stage the original"):
                            audit.verify_copied_manifest(manifest)
                        manifest.write_bytes(raw)
                        data.write_bytes(b'{"sample": 2}')
                        with self.assertRaisesRegex(ValueError, "hash mismatch"):
                            audit.verify_copied_manifest(manifest)
                        data.unlink()
                        with self.assertRaises(FileNotFoundError):
                            audit.verify_copied_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
