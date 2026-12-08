import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from silvi.models import download


class DownloadTest(unittest.TestCase):
    def test_resumes_short_response_and_verifies_digest(self):
        payload = b"verified model"
        calls = []
        def open_response(request, timeout):
            calls.append(request.get_header("Range"))
            response = io.BytesIO(payload[:5] if len(calls) == 1 else payload[5:])
            response.status = 200 if len(calls) == 1 else 206
            response.headers = {"Content-Length": str(len(payload))}
            if response.status == 206:
                response.headers = {"Content-Range": f"bytes 5-{len(payload)-1}/{len(payload)}",
                                    "Content-Length": str(len(payload)-5)}
            return response
        with tempfile.TemporaryDirectory() as tmp, patch("silvi.models.urlopen", open_response), \
                patch("silvi.models.sleep"), patch("silvi.models.FILES", {
                    "test.gguf": ("test", hashlib.sha256(payload).hexdigest())}):
            folder = Path(tmp)
            download(folder)
            download(folder)
            self.assertEqual((folder / "test.gguf").read_bytes(), payload)
            self.assertEqual(calls, [None, "bytes=5-"])
            self.assertFalse((folder / "test.part").exists())
