import base64
import http.client
import io
import json
import unittest
from unittest.mock import Mock, patch

from tools import serve

try:
    from PIL import Image
except ImportError:
    Image = None


def _tiny_png_b64():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _post_chat(body):
    """Drive do_POST through a fake socket; return (status, error_message)."""
    ctx = Mock(
        vision_enabled=True, model_id="fake", default_max_tokens=8,
        max_seq=100000, id_think_start=-1, id_think_end=-2,
    )
    ctx.image_pad_id.return_value = 999
    ctx.encode_chat.return_value = ([999], False)
    handler_cls = serve.make_handler(ctx)
    h = handler_cls.__new__(handler_cls)
    data = json.dumps(body).encode()
    h.client_address = ("127.0.0.1", 12345)
    headers = http.client.HTTPMessage()
    headers["Content-Length"] = str(len(data))
    h.headers = headers
    h.rfile = io.BytesIO(data)
    wire = io.BytesIO()
    h.wfile = wire
    h.path = "/v1/chat/completions"
    h.command = "POST"
    h.request_version = "HTTP/1.1"
    h.requestline = f"POST /v1/chat/completions HTTP/1.1"
    h.close_connection = False
    with patch.object(h, "log_message"), patch.object(h, "_check_auth", return_value=True):
        h.do_POST()
    head, _, payload = wire.getvalue().partition(b"\r\n\r\n")
    return int(head.split()[1]), json.loads(payload or b"{}")


@unittest.skipUnless(Image is not None, "Pillow not installed")
class ImageDecodeTests(unittest.TestCase):
    def test_decompression_bomb_becomes_value_error(self):
        # A tiny real PNG header + lowered MAX_IMAGE_PIXELS trips the bomb
        # guard on .convert() without allocating anything large.
        self.addCleanup(setattr, Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS)
        Image.MAX_IMAGE_PIXELS = 100
        with self.assertRaises(ValueError):
            serve._decode_image_to_768_rgb(_tiny_png_b64())

    def test_bad_image_data_is_value_error(self):
        bad = base64.b64encode(b"not an image").decode()
        with self.assertRaises((ValueError, OSError)):
            serve._decode_image_to_768_rgb(bad)

    def test_invalid_b64_is_value_error(self):
        with self.assertRaises(ValueError):
            serve._decode_image_to_768_rgb("!!!not-base64!!!")

    def test_bomb_image_yields_http_400(self):
        body = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _tiny_png_b64()}},
        ]}], "max_tokens": 8}
        old = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = 100
            status, resp = _post_chat(body)
        finally:
            Image.MAX_IMAGE_PIXELS = old
        self.assertEqual(status, 400)
        self.assertEqual(resp["error"]["type"], "invalid_request_error")

    def test_garbage_image_yields_http_400(self):
        bad = base64.b64encode(b"junk").decode()
        body = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + bad}},
        ]}], "max_tokens": 8}
        status, resp = _post_chat(body)
        self.assertEqual(status, 400)
        self.assertEqual(resp["error"]["type"], "invalid_request_error")


if __name__ == "__main__":
    unittest.main()
