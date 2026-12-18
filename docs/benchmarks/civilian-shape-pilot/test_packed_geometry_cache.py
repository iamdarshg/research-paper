from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from packed_geometry_cache import get_or_build, record_path, read_record
from cache_hilift_xyz import cache_case
from geometry_stl import SHAPE
from stream_hilift_stls import Mesh

class CacheTest(unittest.TestCase):
    def test_full_3d_axes_roundtrip_and_no_second_build(self):
        v = np.zeros(SHAPE, dtype=bool)
        v[2, 7, 29] = True
        v[18, 14, 4:11] = True
        with TemporaryDirectory() as folder:
            a = get_or_build(folder, "source", "recipe", SHAPE, lambda: v)
            f = record_path(folder, "source", "recipe", SHAPE)
            self.assertEqual(f.stat().st_size, 4128)
            self.assertNotEqual(f, record_path(folder, "source", "recipe-v2", SHAPE))
            self.assertNotEqual(f, record_path(folder, "source", "recipe", (16,16,16)))
            b = get_or_build(folder, "source", "recipe", SHAPE, lambda: self.fail("rebuilt valid cache"))
            np.testing.assert_array_equal(v, a)
            np.testing.assert_array_equal(v, b)
            f.write_bytes(bytes(4128))
            with self.assertRaises(ValueError):
                read_record(f, SHAPE)
            np.testing.assert_array_equal(v, get_or_build(folder, "source", "recipe", SHAPE, lambda: v))

    def test_hilift_aoa_aliases_share_verified_cache_and_evict_raw(self):
        sha = "a" * 64
        a = Mesh(1, "4", 200, sha)
        b = Mesh(1, "6", 200, sha)
        v = np.zeros(SHAPE, dtype=bool)
        v[2, 7, 29] = True
        def fetch_fixture(mesh, work):
            p = Path(work) / (mesh.case + ".stl")
            p.write_text("fixture")
            return p
        with TemporaryDirectory() as folder, patch("cache_hilift_xyz.fetch", side_effect=fetch_fixture) as fetch, patch(
            "cache_hilift_xyz.raster_surface", return_value=(v, None)
        ) as convert:
            cache = Path(folder) / "cache"
            scratch = Path(folder) / "scratch"
            first = cache_case(a, cache, scratch)
            self.assertFalse(list(scratch.iterdir()))
            second = cache_case(b, cache, scratch)
            self.assertEqual(first, second)
            self.assertEqual((fetch.call_count, convert.call_count), (1, 1))
            np.testing.assert_array_equal(v, read_record(second, SHAPE))

if __name__ == "__main__":
    unittest.main()
