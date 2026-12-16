import contextlib
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from tools import scaffold

FORK_RELEASES = "https://github.com/skygunner/qwen4_fast/releases"
LATEST = "https://api.github.com/repos/skygunner/qwen4_fast/releases/latest"


def make_tarball(payload: bytes = b"new-binary\n") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo("qwen4_fast")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.state_file = self.root / "state.json"
        self.server_file = self.root / "server.json"
        self.asset_name = "qwen4_fast-linux-x86_64.tar.gz"
        self.archive = make_tarball()
        self.sha = hashlib.sha256(self.archive).hexdigest()
        self.archive_url = f"https://downloads.example.test/{self.asset_name}"
        self.sums_url = "https://downloads.example.test/SHA256SUMS.txt"
        self.calls = []

    def good_release(self, **kw):
        rel = {
            "tag_name": "v9.9.9",
            "published_at": "2026-01-01T00:00:00Z",
            "prerelease": False,
            "draft": False,
            "html_url": "https://github.com/skygunner/qwen4_fast/releases/tag/v9.9.9",
            "assets": [
                {"name": self.asset_name, "size": len(self.archive),
                 "browser_download_url": self.archive_url},
                {"name": "SHA256SUMS.txt", "size": 100,
                 "browser_download_url": self.sums_url},
            ],
        }
        rel.update(kw)
        return rel

    def router(self, routes):
        def fake_urlopen(req, timeout=None):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.startswith("https://example.test/"):
                self.assertIsNone(req.get_header("Authorization"))
            self.calls.append(url)
            if url not in routes:
                raise AssertionError(f"unexpected urlopen: {url}")
            val = routes[url]
            if isinstance(val, Exception):
                raise val
            return io.BytesIO(val)
        return fake_urlopen

    def run_update(self, routes, argv=(), env_extra=None):
        env = {k: v for k, v in os.environ.items() if k != "QWEN4_RELEASE_API_URL"}
        if env_extra:
            env.update(env_extra)
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env, clear=True), \
             patch.object(scaffold, "_platform_release_asset_name", return_value=self.asset_name), \
             patch.object(scaffold, "STATE_FILE", self.state_file), \
             patch.object(scaffold, "SERVER_FILE", self.server_file), \
             patch.object(scaffold, "probe_qwen4_health", return_value=("free", {})), \
             patch.object(scaffold.urllib.request, "urlopen", side_effect=self.router(routes)):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    scaffold.cmd_update(self.repo, list(argv))
                    code = None
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else 1
        return code, out.getvalue() + err.getvalue()

    def api_bytes(self, rel):
        return json.dumps(rel).encode()

    def test_missing_latest_has_manual_link_and_no_fallback(self):
        code, output = self.run_update({LATEST: urllib.error.HTTPError(LATEST, 404, "Not Found", {}, None)})
        self.assertEqual(code, 1)
        self.assertIn(FORK_RELEASES, output)
        self.assertEqual(self.calls, [LATEST])

    def test_incompatible_release_refused_before_download(self):
        assets = self.good_release()["assets"]
        sm86 = dict(assets[0], name="qwen4_fast-linux-x86_64-sm86.tar.gz")
        for kw in (dict(prerelease=True), dict(draft=True), dict(assets=[sm86, assets[1]]),
                   dict(assets=[assets[0]]), dict(tag_name="")):
            for args in ([], ["--check"]):
                with self.subTest(release=kw, args=args):
                    self.calls.clear()
                    code, output = self.run_update({LATEST: self.api_bytes(self.good_release(**kw))}, args)
                    self.assertEqual(code, 1)
                    self.assertIn(FORK_RELEASES, output)
                    self.assertEqual(self.calls, [LATEST])

    def test_missing_sum_entry_refused(self):
        routes = self.good_routes(LATEST)
        routes[self.sums_url] = b""
        code, output = self.run_update(routes)
        self.assertEqual(code, 1)
        self.assertIn("SHA256SUMS.txt", output)
        self.assertFalse((self.repo / "qwen4_fast").exists())

    def good_routes(self, api_url, sha=None):
        sums = f"{sha or self.sha}  {self.asset_name}\n".encode()
        return {
            api_url: self.api_bytes(self.good_release()),
            self.archive_url: self.archive,
            self.sums_url: sums,
        }

    def test_custom_override_preserved_installs_verified_with_prev(self):
        (self.repo / "qwen4_fast").write_text("old\n")
        api_url = "https://example.test/custom/releases/latest"
        code, output = self.run_update(
            self.good_routes(api_url), env_extra={"QWEN4_RELEASE_API_URL": api_url, "GITHUB_TOKEN": "test-only"})
        self.assertIsNone(code, output)
        self.assertEqual(self.calls[0], api_url)
        self.assertEqual((self.repo / "qwen4_fast").read_bytes(), b"new-binary\n")
        self.assertEqual((self.repo / "qwen4_fast.prev").read_text(), "old\n")
        state = json.loads(self.state_file.read_text())
        self.assertEqual(state.get("binary_release_tag"), "v9.9.9")

    def test_hash_mismatch_aborts_without_modifying_existing(self):
        (self.repo / "qwen4_fast").write_text("old\n")
        api_url = "https://example.test/custom/releases/latest"
        bad = "0" * 64
        code, output = self.run_update(
            self.good_routes(api_url, sha=bad),
            env_extra={"QWEN4_RELEASE_API_URL": api_url, "GITHUB_TOKEN": "test-only"})
        self.assertEqual(code, 1)
        self.assertEqual((self.repo / "qwen4_fast").read_text(), "old\n")

    def test_check_mode_stable_reports_update(self):
        url = LATEST
        code, output = self.run_update({url: self.api_bytes(self.good_release())}, ["--check"])
        self.assertIsNone(code, output)
        self.assertIn("v9.9.9", output)


if __name__ == "__main__":
    unittest.main()
