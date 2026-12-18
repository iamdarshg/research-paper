import io
import unittest
import zlib
from unittest.mock import patch
import download_pilot_inputs as d

class Response(io.BytesIO):
    def __init__(self, payload, status, content_range):
        super().__init__(payload)
        self.status = status
        self.headers = {"Content-Range": content_range}

class DownloaderTests(unittest.TestCase):
    def test_valid_range(self):
        with patch.object(d, "req", return_value=Response(b"abc", 206, "bytes 8-10/20")) as req:
            self.assertEqual(d.range_bytes("https://example.com/test", 8, 3, 20), b"abc")
            self.assertEqual(req.call_args.args[1]["Range"], "bytes=8-10")

    def test_full_http_response_is_never_read(self):
        f = Response(b"does not matter", 200, None)
        with patch.object(d, "req", return_value=f), patch.object(f, "read") as read:
            with self.assertRaises(ValueError):
                d.range_bytes("https://example.com/test", 8, 3, 20)
            read.assert_not_called()

    def test_wrong_and_short_range(self):
        for data, header in [(b"abc", "bytes 7-9/20"), (b"ab", "bytes 8-10/20")]:
            with patch.object(d, "req", return_value=Response(data, 206, header)):
                with self.assertRaises(ValueError):
                    d.range_bytes("https://example.com/test", 8, 3, 20)

    def test_zip_member_integrity(self):
        payload = b"original STL bytes"
        c = zlib.compressobj(wbits=-15)
        raw = c.compress(payload) + c.flush()
        self.assertEqual(d.wing_bytes(raw, len(payload), zlib.crc32(payload), d.sha(payload)), payload)
        for data, count, crc, digest in [
            (raw[:-1], len(payload), zlib.crc32(payload), d.sha(payload)),
            (raw, 2, zlib.crc32(payload), d.sha(payload)),
            (raw, len(payload), 0, d.sha(payload)),
            (raw, len(payload), zlib.crc32(payload), "0"*64),
        ]:
            with self.assertRaises((ValueError, zlib.error)):
                d.wing_bytes(data, count, crc, digest)

if __name__ == "__main__":
    unittest.main()
