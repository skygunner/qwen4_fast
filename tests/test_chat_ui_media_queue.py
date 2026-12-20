"""Exercise composer/queue generation in Node with a controlled stream."""
import re
import shutil
import subprocess
import unittest
from pathlib import Path

HTML = Path(__file__).resolve().parent.parent / "tools" / "chat_ui.html"


@unittest.skipUnless(shutil.which("node"), "node not available")
class MediaQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = HTML.read_text(encoding="utf-8")

        def section(start, end):
            offset = cls.html.index(start)
            return cls.html[offset:cls.html.index(end, offset)]

        cls.js = "\n".join([
            section("const state = {", "const ui = {"),
            section("const WS = {", "const Store ="),
            section("function newConv(", "function convToMarkdown("),
            section("const isValidSeed =", "const autoTemp ="),
            section("const isBusy =", "/* ==="),
            section("async function sendUserTurn(", "$('#queueSendNow').addEventListener"),
            section("function submitComposer(", "/* ---------- Attachments ---------- */"),
        ]) + r"""
        const assert = require('node:assert/strict');
        const noop = () => {};
        const input = {value: ''}, queueChip = {}, nodeEls = new Map(), art = {};
        const $ = () => ({}), isMobile = () => true, isNearBottom = () => false;
        const closeSlash = noop, closeSettings = noop, persist = noop;
        const renderThread = noop, renderHeader = noop, scrollToBottom = noop;
        const renderSidebar = noop, updateContext = noop, updateComposerState = noop;
        const renderPill = noop, pollTelemetry = noop, renderAttachments = noop, resizeInput = noop;
        const clearInterval = noop, setInterval = noop;
        let teleSeq = 0, seq = 0;
        const uid = prefix => `${prefix}-${++seq}`;
        const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
        const timers = [], requests = [];
        const setTimeout = fn => timers.push(fn);
        const streamChat = payload => new Promise((resolve, reject) => {
          requests.push({payload, resolve, reject});
        });
        function media(name) {
          return {
            attachments: [{id: `${name}-file`, name: `${name}.txt`, text: name, lang: 'txt', size: 1, tokens: 1}],
            images: [{id: `${name}-image`, name: `${name}.jpg`, size: 1, dataUrl: `data:image/jpeg;base64,${name}`}],
            videos: [{id: `${name}-video`, name: `${name}.mp4`, size: 1, dataUrl: `data:video/mp4;base64,${name}`}],
          };
        }
        const empty = {attachments: [], images: [], videos: []};
        function assertDraft(text, expected) {
          assert.equal(input.value, text);
          for (const key of Object.keys(empty)) assert.deepEqual(state[key], expected[key]);
        }
        function send(name) {
          input.value = name;
          Object.assign(state, media(name));
          submitComposer();
          assertDraft('', empty);
        }
        function assertRequest(name) {
          const parts = requests.at(-1).payload.messages.at(-1).content;
          assert.match(parts[0].text, new RegExp(`<file name="${name}\\.txt">`));
          assert.equal(parts[1].image_url.url, media(name).images[0].dataUrl);
          assert.equal(parts[2].video.url, media(name).videos[0].dataUrl);
        }
        async function finish(error) {
          const request = requests.at(-1);
          if (error) request.reject(error);
          else request.resolve({});
          await new Promise(setImmediate);
          assert.equal(state.stream, null);
        }
        function next(name) {
          assert.equal(timers.length, 1);
          timers.shift()();
          assertRequest(name);
        }
        function sendThree() {
          send('first');
          send('second');
          send('third');
          assertRequest('first');
          assert.deepEqual(state.queue.map(q => q.text), ['second', 'third']);
          assert.equal(requests.length, 1);
        }
        """

    def run_js(self, scenario):
        script = self.js + "\n(async () => {\n" + scenario + "\n})().catch(err => { console.error(err); process.exitCode = 1; });"
        result = subprocess.run(
            ["node", "-"], input=script, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_javascript_syntax(self):
        scripts = re.findall(r"<script>(.*?)</script>", self.html, re.DOTALL)
        self.assertTrue(scripts)
        for script in scripts:
            subprocess.run(["node", "--check", "-"], input=script, text=True, check=True, timeout=10)

    def test_first_failure_restores_own_media_and_queue_keeps_order(self):
        self.run_js(r"""
          sendThree();
          await finish(new Error('first failed'));
          assertDraft('', media('first'));
          assert.deepEqual(state.queue.map(q => q.text), ['second', 'third']);
          next('second');
          await finish();
          assertDraft('', media('first'));
          Object.assign(state, empty);
          next('third');
          await finish(new Error('third failed'));
          assertDraft('', media('third'));
          assert.equal(state.queue.length, 0);
          assert.equal(requests.length, 3);
        """)

    def test_first_queued_failure_restores_its_media(self):
        self.run_js(r"""
          sendThree();
          await finish();
          assertDraft('', empty);
          next('second');
          await finish(new Error('second failed'));
          assertDraft('', media('second'));
          next('third');
          await finish();
          assertDraft('', media('second'));
        """)

    def test_failure_preserves_new_draft(self):
        for draft, expected in [
            ("input.value = 'new draft';", "assertDraft('new draft', empty);"),
            ("Object.assign(state, media('draft'));", "assertDraft('', media('draft'));"),
        ]:
            with self.subTest(draft=draft):
                self.run_js(f"""
                  sendThree();
                  {draft}
                  await finish(new Error('first failed'));
                  {expected}
                  next('second');
                  await finish(new Error('second failed'));
                  {expected}
                  next('third');
                  await finish();
                  {expected}
                """)

    def test_abort_and_other_chat_do_not_restore(self):
        self.run_js(r"""
          send('first');
          await finish(Object.assign(new Error('aborted'), {name: 'AbortError'}));
          assertDraft('', empty);
          timers.shift()();
          send('second');
          WS.currentId = null;
          WS.draft = newConv(null);
          await finish(new Error('second failed'));
          assertDraft('', empty);
        """)


if __name__ == "__main__":
    unittest.main()
