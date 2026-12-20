"""Exercise the chat UI in Node with mocked fetch responses and DOM elements."""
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
            section("const estTokens =", "function safeUrl("),
            section("const state = {", "const ui = {"),
            section("const WS = {", "const Store ="),
            section("function newConv(", "function convToMarkdown("),
            section("const isValidSeed =", "const autoTemp ="),
            section("const isBusy =", "/* ==="),
            section("function actBtn(", "function thoughtEl("),
            section("function createThinkSplitter(", "$('#queueSendNow').addEventListener"),
            section("function submitComposer(", "/* ---------- Attachments ---------- */"),
            section("function renderAttachments(", "$('#attachBtn').addEventListener"),
            section("function contextStats(", "function teleVal2("),
            section("const COMPACT_PROMPT =", "/* ==="),
        ]) + r"""
        const assert = require('node:assert/strict');
        const noop = () => {};
        const input = {value: ''}, queueChip = {}, nodeEls = new Map(), art = {};
        const $ = () => ({}), isMobile = () => true, isNearBottom = () => false;
        const closeSlash = noop, closeSettings = noop, authHeaders = noop;
        const renderThread = noop, renderHeader = noop, scrollToBottom = noop;
        const renderSidebar = noop, replaceMsgEl = noop, updateComposerState = noop;
        const renderPill = noop, pollTelemetry = noop, resizeInput = noop;
        const clearInterval = noop, setInterval = noop, requestAnimationFrame = noop;
        const saves = [], notices = [], persist = c => saves.push(cloneJSON(c)), toast = msg => notices.push(msg);
        const ctxTxt = {}, ctxPop = {hidden: true}, ctxBtn = {setAttribute: noop};
        const ctxRing = {querySelector: () => ctxBtn, classList: {toggle: noop}};
        const attRow = {replaceChildren(...chips) { this.chips = chips; }};
        const ic = noop, esc = s => s, renderMarkdown = s => s;
        const el = (tag, className) => ({
          className, dataset: {}, children: [], querySelector() { return this; },
          appendChild(child) { this.children.push(child); },
          addEventListener(type, handler) { this[type] = handler; },
        });
        let teleSeq = 0, seq = 0;
        const uid = prefix => `${prefix}-${++seq}`;
        const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
        const timers = [], requests = [];
        const setTimeout = fn => timers.push(fn);
        let fetch = (url, {body}) => new Promise((resolve, reject) => {
          requests.push({url, payload: JSON.parse(body), resolve, reject});
        });
        const chunk = (content, finish_reason = null) =>
          'data: ' + JSON.stringify({choices: [{index: 0, delta: {content}, finish_reason}]}) + '\n\n';
        const done = 'data: [DONE]\n\n';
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
          else request.resolve(new Response(chunk('', 'stop') + done));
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
        script = (self.js + "\n(async () => {\n" + scenario +
                  "\nconsole.log('finished');\n})().catch(err => { console.error(err); process.exitCode = 1; });")
        result = subprocess.run(
            ["node", "-"], input=script, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('finished', result.stdout)

    def test_javascript_syntax(self):
        scripts = re.findall(r"<script>(.*?)</script>", self.html, re.DOTALL)
        self.assertTrue(scripts)
        for script in scripts:
            subprocess.run(["node", "--check", "-"], input=script, text=True, check=True, timeout=10)

    def test_stream_boundaries_metadata_and_cleanup(self):
        self.run_js(r"""
          const wire = (': keepalive\n\n' + chunk('你<th') + chunk('ink>x</think>好', 'stop') +
            'data: {"choices":[],"usage":{"completion_tokens":3},"timings":{"decode_tps":7}}\n\n' + done)
            .replaceAll('\n', '\r\n');
          let cancelled = false, content = '', reasoning = '';
          const body = new ReadableStream({
            start(controller) {
              for (const byte of Buffer.from(wire)) controller.enqueue(Uint8Array.of(byte));
            },
            cancel() { cancelled = true; },
          });
          fetch = async () => ({ok: true, body});
          const result = await streamChat({}, undefined, {
            onContent: t => content += t, onReasoning: t => reasoning += t,
          });
          assert.equal(content, '你好');
          assert.equal(reasoning, 'x');
          assert.deepEqual(result, {finishReason: 'stop', usage: {completion_tokens: 3}, timings: {decode_tps: 7}});
          assert.equal(cancelled, true);
          assert.equal(body.locked, false);
        """)

    def test_compact_requires_complete_nonempty_stop(self):
        self.run_js(r"""
          const c = newConv(null);
          ensureSaved(c);
          const u = addChild(c, 'root', {role: 'user', content: 'original question'});
          const a = addChild(c, u.id, {role: 'assistant', content: 'original answer'});
          const partial = chunk('partial'), stop = chunk('', 'stop'), length = chunk('', 'length');
          for (const wire of [partial, partial + stop, partial + done, partial + length + done,
              partial + length + stop + done, partial + chunk('', 'tool_calls') + done,
              partial + chunk('', 'error') + done, partial + 'data: {"error":{"message":"failed"}}\n\n' + stop + done,
              partial + 'data: {bad json}\n\n' + stop + done, partial + 'data: {}\n\n' + stop + done,
              partial + chunk(42) + stop + done, partial + stop + 'data: [DONE',
              partial + stop + 'data: {"error":"late failure"}\n\n' + done,
              partial + 'event: error\n' + stop + done, chunk('  ', 'stop') + done,
              chunk(' <think>private</think>  ', 'stop') + done, chunk('<think>unfinished', 'stop') + done]) {
            const before = cloneJSON(c), messages = buildMessages(c, getPath(c));
            const response = new Response(wire);
            fetch = async () => response;
            await compactConversation();
            assert.match(notices.at(-1), /Compaction failed/);
            assert.equal(state.compacting, false);
            assert.deepEqual(c, before);
            assert.deepEqual(buildMessages(c, getPath(c)), messages);
            assert.equal(saves.length, 0);
            assert.equal(response.body.locked, false);
          }
          fetch = async () => new Response(chunk('<think>hidden</think> summary ', 'stop') + done.trimEnd());
          await compactConversation();
          assert.equal(saves.length, 1);
          assert.equal(c.compact.afterId, a.id);
          assert.equal(c.compact.summary, 'summary');
          const saved = cloneJSON(c.compact);
          fetch = async () => new Response(partial + length + done);
          await compactConversation();
          assert.deepEqual(c.compact, saved);
          assert.equal(saves.length, 1);
        """)

    def test_partial_reply_is_retryable_length_and_abort_keep_their_labels(self):
        self.run_js(r"""
          const c = newConv(null);
          fetch = async () => new Response(chunk('partial<th'));
          await sendUserTurn(c, 'question');
          const a = getPath(c).at(-1);
          assert.equal(a.content, 'partial<th');
          assert.match(a.error, /incomplete|ended|interrupted/i);
          assert.equal(a.errorNoRetry, false);
          assert.equal(a.stats, null);
          assert.deepEqual(buildMessages(c, getPath(c)), [{role: 'user', content: 'question'}]);
          fetch = async () => new Response(chunk('draft') + 'data: {"error":{"message":"worker failed"}}\n\n');
          await generate(c, a);
          assert.equal(a.content, 'draft');
          assert.equal(a.error, 'worker failed');
          const msg = renderMsg(c, a, true);
          assert.equal(msg.children.find(e => e.className === 'assistant-body md').innerHTML, 'draft');
          assert.match(msg.children.find(e => e.className === 'err-box').innerHTML, /data-act="retry"/);
          fetch = async () => new Response(chunk('retry', 'length') + done);
          await generate(c, a);
          assert.equal(a.error, null);
          assert.equal(a.content, 'retry');
          assert.ok(statsItems(a).some(([text]) => text.includes('truncated')));
          fetch = async (_, {signal}) => ({ok: true, body: new ReadableStream({
            start(controller) {
              controller.enqueue(Buffer.from(chunk('stopped here')));
              signal.addEventListener('abort', () => controller.error(signal.reason));
            },
          })});
          const pending = generate(c, a);
          await new Promise(setImmediate);
          state.stream.ctrl.abort();
          await pending;
          assert.equal(a.content, 'stopped here');
          assert.equal(a.error, null);
          assert.equal(a.stats.stopped, true);
          assert.equal(state.stream, null);
        """)

    def test_remove_media_refreshes_context_immediately(self):
        self.run_js(r"""
          Object.assign(state, media('item'));
          renderAttachments();
          updateContext();
          assert.equal(ctxTxt.textContent, '841 / —');
          attRow.chips[1].click();
          assert.equal(ctxTxt.textContent, '265 / —');
          attRow.chips[1].click();
          assert.equal(ctxTxt.textContent, '9 / —');
          attRow.chips[0].click();
          assert.equal(ctxTxt.textContent, '0 / —');
          assert.equal(attRow.hidden, true);
        """)

    def test_search_stop_even_if_response_resolves_and_timeout_still_generates(self):
        self.run_js(r"""
          const c = newConv(null);
          const pending = sendUserTurn(c, 'search', [], true);
          assert.equal(requests[0].url, '/v1/search');
          input.value = 'queued';
          submitComposer();
          state.searchCtrl.abort();
          requests[0].resolve(new Response('{"results":[]}'));
          await new Promise(setImmediate);
          assert.equal(requests.length, 1);
          await pending;
          const [u, a] = getPath(c);
          assert.equal(u.search, null);
          assert.equal(a.stats.stopped, true);
          assert.equal(saves.at(-1).nodes[a.id].stats.stopped, true);
          assert.equal(isBusy(), false);
          timers.at(-1)();
          assert.equal(requests[1].payload.messages.at(-1).content, 'queued');
          await finish();
          const timeout = sendUserTurn(c, 'timeout', [], true);
          state.searchCtrl.abort('timeout');
          requests.at(-1).reject(new Error('timeout'));
          await new Promise(setImmediate);
          assert.equal(getPath(c).at(-2).search.error, 'timed out');
          assert.equal(requests.at(-1).url, '/v1/chat/completions');
          await finish();
          await timeout;
          assert.equal(getPath(c).at(-1).stats.finish, 'stop');
        """)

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
