"""Run against a local vision-enabled server with 4096-token chunks and prefix caching."""
import base64
import json
import os
import time
import urllib.request


def ask(text, rgb=None):
    content = [{"type": "text", "text": " a" * 3980}] if rgb else []
    if rgb is not None:
        ppm = b"P6\n384 384\n255\n" + bytes(rgb) * (384 * 384)
        url = "data:image/x-portable-pixmap;base64," + base64.b64encode(ppm).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    content.append({"type": "text", "text": text})
    body = dict(model="qwen4-35b-a3b", temperature=0, reasoning_effort="off", max_tokens=16,
                messages=[{"role": "user", "content": content}])
    headers = {"Content-Type": "application/json"}
    if os.environ.get("QWEN4_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["QWEN4_API_KEY"]
    port = int(os.environ.get("QWEN4_PORT", 8080))
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        result = json.load(resp)
    answer = result["choices"][0]["message"]["content"].strip().lower()
    n = result["usage"]["prompt_tokens"]
    print(n, answer, round(time.monotonic() - start, 3), flush=True)
    assert n > 4096
    return answer


if __name__ == "__main__":
    # The image spans the first chunk boundary. All three token sequences are identical.
    prompt = "Name the color of this image. One word."
    for expected, rgb in [("red", (255, 0, 0)), ("blue", (0, 0, 255)), ("red", (255, 0, 0))]:
        assert ask(prompt, rgb).strip(".") == expected
    text = " a" * 4200 + "\nReply with only OK."
    assert ask(text) == ask(text) == "ok"
