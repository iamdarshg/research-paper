import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stream_hilift_stls as s


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.raw = b"native geometry fixture"
        sha = hashlib.sha256(self.raw).hexdigest()
        self.meshes = [s.Mesh(i, "4", len(self.raw), sha) for i in range(1, 7)]

    def test_windows_cover_all_cases_in_order_and_evict(self):
        with tempfile.TemporaryDirectory() as root, patch.object(
            s, "urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(self.raw)
        ) as network:
            with s.open_windows(self.meshes, root) as windows:
                first = next(windows)
                self.assertEqual(len(first), 5)
                self.assertEqual([p.read_bytes() for p in first], [self.raw] * 5)
                second = next(windows)
                self.assertFalse(any(p.exists() for p in first))
                self.assertEqual(len(second), 1)
                self.assertEqual([p.stem for p in first + second], [m.case for m in self.meshes])
                self.assertEqual(list(windows), [])
            self.assertFalse(any(Path(root).iterdir()))
            self.assertEqual(network.call_count, 6)

    def test_consumer_failure_evicts_active_window(self):
        with tempfile.TemporaryDirectory() as root, patch.object(
            s, "urlopen", side_effect=lambda *_a, **_kw: io.BytesIO(self.raw)
        ):
            with self.assertRaisesRegex(RuntimeError, "consumer failed"):
                with s.open_windows(self.meshes, root) as windows:
                    next(windows)
                    raise RuntimeError("consumer failed")
            self.assertFalse(any(Path(root).iterdir()))

    def test_bad_payloads_are_not_published(self):
        for raw in [self.raw[:-1], self.raw + b"x", b"x" + self.raw[1:]]:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as root, patch.object(
                s, "urlopen", return_value=io.BytesIO(raw)
            ):
                with self.assertRaises(ValueError):
                    s.fetch(self.meshes[0], root)
                self.assertFalse(any(Path(root).iterdir()))

    def test_release_index_matches_case_matrix(self):
        meshes = s.load_index()
        geometries = {m.geometry_id for m in meshes}
        aoas = {m.aoa for m in meshes}
        self.assertEqual((len(geometries), len(aoas)), (180, 10))
        self.assertEqual({(m.geometry_id, m.aoa) for m in meshes}, {
            (geometry, aoa) for geometry in geometries for aoa in aoas
        })
        self.assertEqual(next(m.sha256 for m in meshes if m.case == "geo_LHC001_AoA_4"),
                         "ab0f59a9e20f792db86bc387ff67b672193b0804d875371bb12c6e2c4008e3ce")


if __name__ == "__main__":
    unittest.main()
