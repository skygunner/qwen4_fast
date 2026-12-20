import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import serve


class HealthExposureTests(unittest.TestCase):
    def health(self, address, key, headers=b"", path="/health"):
        ctx = SimpleNamespace(
            api_key=key,
            model_id="test-model",
            max_seq=4096,
            track="nvfp4",
            models_dir="/local/models",
            precision="fp6",
            bind_host="0.0.0.0",
            backend_desc="/secret/path/engine --flag",
            worker=SimpleNamespace(default_mode="hybrid", sampling_enabled=True),
        )
        wire = io.BytesIO()
        handler_cls = serve.make_handler(ctx)
        handler = handler_cls.__new__(handler_cls)
        handler.server = SimpleNamespace(server_port=80)
        handler.client_address = (address, 12345)
        handler.rfile = io.BytesIO(
            f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n".encode()
            + headers
            + b"\r\n"
        )
        handler.wfile = wire
        with patch.object(handler, "log_message"):
            handler.handle_one_request()
        raw = wire.getvalue()
        status = int(raw.split()[1])
        body = json.loads(raw.split(b"\r\n\r\n", 1)[1])
        return status, body

    def test_startup_records_only_known_model_details(self):
        models = Path(__file__).parent / '..' / 'models'
        base = ['serve.py', '--no-log-file', '--models-dir', str(models), '--tokenizer', str(Path(__file__).parent),
                '--api-key', 'test']
        for backend, flags, precision in [('nvfp4', [], 'fp6'), ('nvfp4', ['--fp4'], 'fp4'),
                                          ('iq3_xxs', [], None), ('metal', [], None),
                                          ('custom', ['--track', 'nvfp4', '--engine-cmd', 'fake --fp4'], None)]:
            with (self.subTest(backend=backend, flags=flags),
                  patch.object(serve.sys, 'argv', base + flags),
                  patch.object(serve.sys, 'stdout', io.StringIO()), patch.object(serve.sys, 'stderr', io.StringIO()),
                  patch.object(serve, 'build_default_engine_cmd', return_value=(['fake'], backend)),
                  patch.object(serve, 'load_qwen4_tokenizer'), patch.object(serve, 'EngineWorker'),
                  patch.object(serve, 'binary_supports_sampling', return_value=False),
                  patch.object(serve, 'binary_supports_prefix_cache', return_value=False),
                  patch.object(serve.ThreadingHTTPServer, '__init__', return_value=None),
                  patch.object(serve.ThreadingHTTPServer, 'server_close'),
                  patch.object(serve.ThreadingHTTPServer, 'serve_forever'),
                  patch.object(serve, 'make_handler') as handler):
                serve.main()
                ctx = handler.call_args.args[0]
                self.assertEqual(ctx.models_dir, None if backend == 'custom' else str(models.resolve()))
                self.assertEqual(ctx.precision, precision)

    def test_remote_without_key_gets_minimal_liveness(self):
        for path in ("/health", "/v1/health"):
            status, body = self.health("192.0.2.34", "fake-key", path=path)
            self.assertEqual(status, 200)
            self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})

    def test_remote_with_valid_key_gets_full_detail(self):
        for headers in (b"Authorization: Bearer fake-key\r\n", b"x-api-key: fake-key\r\n"):
            status, body = self.health("192.0.2.34", "fake-key", headers)
            self.assertEqual(status, 200)
            self.assertEqual(body["backend"], "/secret/path/engine --flag")
            self.assertEqual(body["model"], "test-model")
            self.assertEqual(body["models_dir"], "/local/models")
            self.assertEqual(body["precision"], "fp6")
            self.assertEqual(body["host"], "0.0.0.0")
            self.assertTrue(body["api_key_valid"])
            self.assertIsInstance(body["pid"], int)
            self.assertEqual(body["features"], ["search"])

    def test_remote_with_wrong_key_gets_minimal_liveness(self):
        status, body = self.health("192.0.2.34", "fake-key", b"Authorization: Bearer wrong\r\n")
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})

    def test_remote_no_key_configured_gets_minimal_liveness(self):
        for key in ("", "  "):
            status, body = self.health("192.0.2.34", key, b"x-api-key: fake-key\r\n")
            self.assertEqual(status, 200)
            self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})

    def test_loopback_gets_full_detail_without_key(self):
        for address in ("127.0.0.1", "127.0.0.2", "::1"):
            status, body = self.health(address, "")
            self.assertEqual(status, 200)
            self.assertIn("pid", body)
            self.assertIn("backend", body)
            self.assertFalse(body["api_key_valid"])

    def test_bad_origin_remote_with_key_gets_minimal_liveness(self):
        status, body = self.health(
            "192.0.2.34", "fake-key",
            b"Origin: https://untrusted.invalid\r\nx-api-key: fake-key\r\n",
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "service": "qwen4_fast"})


if __name__ == "__main__":
    unittest.main()
