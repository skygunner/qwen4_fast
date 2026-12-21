"""Regression tests for the 2026-12-21 cross-check trust-boundary fixes.

Covers: tool-call nested/unbalanced markers and unparseable container args,
ffconcat video playlist rejection, HF cross-origin Authorization stripping,
Content-Length short-read rejection, TOML inline-table merge refusal, the
image decompression-bomb input guard, and daemon health probes forwarding the
stored API key for non-loopback bindings.
"""
import base64
import http.server
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import serve  # noqa: E402
import scaffold as sc  # noqa: E402
import download_weights as dw  # noqa: E402
import urllib.request  # noqa: E402

PO = "<" + "parameter="
PC = "<" + "/parameter>"
FO = "<" + "function="
FC = "<" + "/function>"


class ToolMarkerTests(unittest.TestCase):
    def setUp(self):
        self.tools = [{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"x": {"type": "string"}, "z": {"type": "object"}}}}}]

    def test_nested_markers_rejected(self):
        body = FO + "f>" + PO + "x>one" + PO + "y>two" + PC + FC
        self.assertIsNone(serve.parse_qwen4_tool_call(body, self.tools))

    def test_unparseable_object_rejected(self):
        body = FO + "f>" + PO + 'z>{"z":' + PC + FC
        self.assertIsNone(serve.parse_qwen4_tool_call(body, self.tools))

    def test_valid_string_still_structures(self):
        body = FO + "f>" + PO + "x>hello" + PC + FC
        r = serve.parse_qwen4_tool_call(body, self.tools)
        self.assertIsNotNone(r)
        self.assertEqual(r["function"]["arguments"], '{"x": "hello"}')


class TomlMergeTests(unittest.TestCase):
    def test_inline_table_conflict_refused(self):
        inline = 'model_providers = { qwen4_fast = { name = "x", base_url = "http://old" } }\n'
        with self.assertRaises(sc.ConfigError):
            sc._upsert_toml_section(inline, "[model_providers.qwen4_fast]",
                                    ['name = "new"', 'base_url = "http://new"'])

    def test_normal_append_valid(self):
        import tomllib
        out = sc._upsert_toml_section('model = "gpt"\n', "[model_providers.qwen4_fast]",
                                      ['name = "q"', 'base_url = "http://x"'])
        tomllib.loads(out)


class ShortReadTests(unittest.TestCase):
    def _handler(self):
        ctx = Mock()
        Handler = serve.make_handler(ctx)
        h = object.__new__(Handler)
        h.close_connection = False
        return h

    def test_short_read_rejected(self):
        h = self._handler()
        h.rfile = io.BytesIO(b'{"a":1}')
        with self.assertRaises(ValueError):
            h._read_exactly(100)
        self.assertTrue(h.close_connection)

    def test_exact_read_ok(self):
        h = self._handler()
        h.rfile = io.BytesIO(b'{"a":1}')
        self.assertEqual(h._read_exactly(7), b'{"a":1}')


class HFRedirectTests(unittest.TestCase):
    def test_cross_origin_strips_authorization(self):
        got = {}

        class Target(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                got["auth"] = self.headers.get("Authorization")
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        ts = http.server.HTTPServer(("127.0.0.1", 0), Target)
        tp = ts.server_address[1]

        class Redir(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{tp}/dest")
                self.end_headers()

            def log_message(self, *a):
                pass

        rs = http.server.HTTPServer(("127.0.0.1", 0), Redir)
        rp = rs.server_address[1]
        threading.Thread(target=ts.serve_forever, daemon=True).start()
        threading.Thread(target=rs.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{rp}/start",
                                         headers={"Authorization": "Bearer SECRET"})
            dw._urlopen(req, timeout=5).read()
            self.assertIsNone(got.get("auth"))
        finally:
            ts.shutdown(); rs.shutdown()

    def test_same_origin_keeps_authorization(self):
        got = {}

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/a":
                    self.send_response(302); self.send_header("Location", "/b"); self.end_headers()
                else:
                    got["auth"] = self.headers.get("Authorization")
                    self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

            def log_message(self, *a):
                pass

        s = http.server.HTTPServer(("127.0.0.1", 0), H)
        port = s.server_address[1]
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            dw._urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/a",
                                               headers={"Authorization": "Bearer KEEP"}), timeout=5).read()
            self.assertEqual(got.get("auth"), "Bearer KEEP")
        finally:
            s.shutdown()


class DaemonProbeTests(unittest.TestCase):
    def test_stop_forwards_stored_key_for_non_loopback(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            old_server, old_state = sc.SERVER_FILE, sc.STATE_FILE
            sc.SERVER_FILE = td / "server.json"
            sc.STATE_FILE = td / "state.json"
            try:
                sc.SERVER_FILE.write_text('{"pid": %d, "port": 18080, "host": "192.168.1.5"}' % os.getpid())
                sc.STATE_FILE.write_text('{"phone_api_key": "secret-key-123"}')
                captured = {}

                def fake_probe(host, port, timeout=1.5, *, api_key=""):
                    captured["host"] = host; captured["key"] = api_key
                    return "qwen4_fast", {"service": "qwen4_fast", "pid": os.getpid()}

                old_probe, old_alive, old_killpg, old_getpgid = (
                    sc.probe_qwen4_health, sc._is_pid_alive, sc.os.killpg, sc.os.getpgid)
                sc.probe_qwen4_health = fake_probe
                n = {"c": 0}

                def alive(pid):
                    n["c"] += 1
                    return n["c"] <= 1

                sc._is_pid_alive = alive
                sc.os.killpg = lambda *a: None
                sc.os.getpgid = lambda pid: pid
                try:
                    self.assertTrue(sc.stop_daemon())
                    self.assertEqual(captured["host"], "192.168.1.5")
                    self.assertEqual(captured["key"], "secret-key-123")
                finally:
                    sc.probe_qwen4_health = old_probe
                    sc._is_pid_alive = old_alive
                    sc.os.killpg = old_killpg
                    sc.os.getpgid = old_getpgid
            finally:
                sc.SERVER_FILE, sc.STATE_FILE = old_server, old_state


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg")
class VideoPlaylistTests(unittest.TestCase):
    def test_ffconcat_rejected_and_valid_video_decodes(self):
        with tempfile.TemporaryDirectory() as td:
            va = os.path.join(td, "a.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
                            "-i", "color=c=red:s=64x64:d=2:r=4", "-pix_fmt", "yuv420p", va], check=True)
            pl = os.path.join(td, "evil.mp4")
            Path(pl).write_text("ffconcat version 1.0\nfile 'a.mp4'\n")
            b64pl = base64.b64encode(Path(pl).read_bytes()).decode()
            self.assertIsNone(serve._decode_video_frames(b64pl, serve.VISION_VIDEO_MAX_PIXELS, 8))
            b64v = base64.b64encode(Path(va).read_bytes()).decode()
            r = serve._decode_video_frames(b64v, serve.VISION_VIDEO_MAX_PIXELS, 8)
            self.assertIsNotNone(r)
            self.assertGreater(len(r[2]), 0)


@unittest.skipUnless(__import__("importlib").util.find_spec("PIL"), "requires Pillow")
class ImageBombTests(unittest.TestCase):
    def test_oversized_input_rejected_before_decode(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            # header claims a huge image; a real decode would allocate gigabytes
            p = os.path.join(td, "big.png")
            img = Image.new("RGB", (1, 1))
            img.save(p)
            # craft an oversized claim by monkeypatching the ceiling very low
            old = serve.VISION_IMAGE_MAX_INPUT_PIXELS
            serve.VISION_IMAGE_MAX_INPUT_PIXELS = 0
            try:
                b64 = base64.b64encode(Path(p).read_bytes()).decode()
                with self.assertRaises(ValueError):
                    serve._decode_image_to_768_rgb(b64)
            finally:
                serve.VISION_IMAGE_MAX_INPUT_PIXELS = old


if __name__ == "__main__":
    unittest.main()