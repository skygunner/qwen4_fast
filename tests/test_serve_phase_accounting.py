"""CPU-only coverage of budgeted generation at the HTTP and worker boundaries."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import Mock, patch

from tools import serve
from tests.test_serve_validation import base_body, make_server_ctx, post


class PhaseAccounting(unittest.TestCase):
    @staticmethod
    def looping_ctx():
        ctx = make_server_ctx()
        ctx.thinking_loop_guard = True
        ctx.think_loop_note_ids = []

        def generate(prompt_ids, max_new, *args, **kwargs):
            token = ord('a') if prompt_ids[-1] == ctx.id_think_end else ord('x')
            for _ in range(max_new):
                yield 'tokens', [token]
            yield 'done', dict(completion_tokens=max_new, decode_tps=50.0, prefill_tps=100.0)

        ctx.worker.stream_tokens = Mock(side_effect=generate)
        return ctx

    def test_guard_boundary_http(self):
        for path in ('/v1/chat/completions', '/v1/messages', '/v1/responses'):
            for limit, count in ((95, 95), (96, 96), (97, 96), (98, 98)):
                with self.subTest(path=path, limit=limit), redirect_stderr(io.StringIO()):
                    ctx = self.looping_ctx()
                    body = base_body(path)
                    body['max_output_tokens' if path.endswith('responses') else 'max_tokens'] = limit
                    code, obj, _ = post(ctx, path, body)
                    self.assertEqual(code, 200)
                    self.assertEqual(ctx.active_requests, 0)
                    self.assertEqual(ctx.last_completion_tokens, count)
                    if path.endswith('messages'):
                        self.assertEqual(obj['stop_reason'], 'max_tokens')
                        self.assertEqual(obj['usage']['output_tokens'], count)
                    elif path.endswith('responses'):
                        self.assertEqual(obj['status'], 'incomplete')
                        self.assertEqual(obj['usage']['output_tokens'], count)
                    else:
                        self.assertEqual(obj['choices'][0]['finish_reason'], 'length')
                        self.assertEqual(obj['usage']['completion_tokens'], count)
                        if limit >= 96:
                            t = obj['timings']
                            self.assertFalse(t['timing_complete'])
                            self.assertEqual(t['untimed_tokens'], 96)
                            self.assertEqual(t['phase_details'][0]['end'], 'loop_guard')
                            self.assertNotIn('prefill_tokens_per_second', t)
                            self.assertEqual(t['timed_tokens'] + t['untimed_tokens'] + t['injected_tokens'], count)

    def test_guard_streaming_at_one_token_remaining(self):
        for path in ('/v1/chat/completions', '/v1/messages', '/v1/responses'):
            with self.subTest(path=path), redirect_stderr(io.StringIO()):
                ctx = self.looping_ctx()
                body = dict(base_body(path), stream=True)
                body['max_output_tokens' if path.endswith('responses') else 'max_tokens'] = 97
                if path.endswith('completions'):
                    body['stream_options'] = {'include_usage': True}
                events = []
                handler = serve.make_handler(ctx)
                with patch.object(serve, 'make_handler', return_value=handler), \
                     patch.object(handler, '_peer_closed', return_value=False), \
                     patch.object(handler, '_send_sse', lambda self, obj: events.append(obj) or True), \
                     patch.object(handler, '_send_sse_event', lambda self, name, obj: events.append(obj) or True):
                    self.assertEqual(post(ctx, path, body)[0], 200)
                self.assertEqual(ctx.active_requests, 0)
                self.assertEqual(ctx.last_completion_tokens, 96)
                if path.endswith('messages'):
                    delta = next(e for e in events if e['type'] == 'message_delta')
                    self.assertEqual(delta['delta']['stop_reason'], 'max_tokens')
                    self.assertEqual(delta['usage']['output_tokens'], 96)
                elif path.endswith('responses'):
                    self.assertEqual(events[-1]['type'], 'response.incomplete')
                    self.assertEqual(events[-1]['response']['usage']['output_tokens'], 96)
                else:
                    final = next(e for e in events if 'timings' in e)
                    self.assertEqual(final['choices'][0]['finish_reason'], 'length')
                    self.assertEqual(final['usage']['completion_tokens'], 96)
                    self.assertFalse(final['timings']['timing_complete'])

    def test_reserve_works_independently_of_loop_guard(self):
        ctx = self.looping_ctx()
        ctx.thinking_loop_guard = False
        ctx.thinking_answer_reserve = 512
        path = '/v1/chat/completions'
        code, reply, _ = post(ctx, path, dict(base_body(path), max_tokens=128))
        self.assertEqual(code, 200)
        self.assertEqual([c.args[1] for c in ctx.worker.stream_tokens.call_args_list], [64, 63])
        self.assertEqual(reply['choices'][0]['message']['content'], 'a' * 63)
        self.assertEqual(reply['timings']['injected_tokens'], 1)
        self.assertTrue(reply['timings']['timing_complete'])

    def test_decode_excludes_first_token_of_each_phase(self):
        for with_ms in (False, True):
            for length in (1, 5):
                ctx = make_server_ctx()

                def phase(n, rate, ms):
                    stats = dict(completion_tokens=n, decode_tps=rate)
                    if with_ms:
                        stats.update(decode_ms=ms, decode_tps=0.0)
                    yield 'tokens', [10] * n
                    yield 'done', stats

                ctx.worker.stream_tokens = Mock(side_effect=[phase(2, 100, 10), phase(length, 200, 20)])
                stats = list(ctx.stream_reply([1], 64, think_budget=(2, 0.0)))[-1][1]
                self.assertAlmostEqual(stats['decode_tps'], 5 / 0.03 if length == 5 else 100.0)
                self.assertEqual(stats['timed_tokens'], 2 + length)
                self.assertEqual(stats['untimed_tokens'], 0)
                self.assertEqual(stats['completion_tokens'], 3 + length)

    def test_repeated_answer_warns_without_truncation(self):
        ctx = make_server_ctx()
        ids = [ctx.id_think_end] + [42] * 2047
        def generate(*args, **kwargs):
            yield 'tokens', ids
            yield 'done', {'completion_tokens': len(ids)}
        ctx.worker.stream_tokens = generate
        ctx.thinking_loop_guard = True
        with redirect_stderr(io.StringIO()) as log:
            events = list(ctx.stream_reply([1], len(ids), starts_in_think=True))
        self.assertEqual(events[0][1], ids)
        self.assertIn('repeated_answer_tail', log.getvalue())

    def test_metal_does_not_drop_requested_sampling(self):
        ctx = make_server_ctx()
        ctx.track = 'metal'
        ctx.worker.sampling_enabled = False
        for path in ('/v1/chat/completions', '/v1/responses', '/v1/messages'):
            for option in ({'temperature': 0.7}, {'top_p': 0.95}, {'top_k': 5}, {'presence_penalty': 1}):
                code, obj, _ = post(ctx, path, {**base_body(path), **option})
                self.assertEqual(code, 400)
                self.assertIn('greedy', obj['error']['message'])
            self.assertEqual(post(ctx, path, dict(base_body(path), temperature=0))[0], 200)

    def test_metal_startup_accepts_explicit_greedy_only(self):
        with tempfile.TemporaryDirectory() as tok, redirect_stderr(io.StringIO()), \
                patch.object(serve.ThreadingHTTPServer, '__init__', side_effect=RuntimeError('reached bind')):
            base = ['serve.py', '--track', 'metal', '--tokenizer', tok, '--models-dir', tok, '--no-log-file']
            for flags in ('--temp 0', '--temperature=0'):
                with patch('sys.argv', base + ['--engine-cmd', 'qwen4_fast_metal ' + flags]):
                    with self.assertRaisesRegex(RuntimeError, 'reached bind'):
                        serve.main()
            for flags in ('--temp 0.7', '--temperature=0.7', '--temp', '--top-k 5', '--allow-sampling'):
                with patch('sys.argv', base + ['--engine-cmd', 'qwen4_fast_metal ' + flags]):
                    with self.assertRaises(SystemExit) as err:
                        serve.main()
                    self.assertEqual(err.exception.code, 2)

    def test_image_on_a_shared_prefix_is_sent_once(self):
        worker = serve.EngineWorker.__new__(serve.EngineWorker)
        worker.default_mode = 'hybrid'
        worker.sampling_enabled = True
        worker.sample_penalties_supported = False
        worker.delta_prompt_supported = True
        worker.lock = serve.threading.Lock()
        worker.proc = Mock(stdin=io.StringIO())
        worker.proc.poll.return_value = None
        prefix = list(range(100))
        worker._last_prompt_arr = serve._prompt_to_i64_array(prefix)
        with patch.object(serve, '_engine_lines', return_value=iter(['T 10', 'DONE 1 10 0 1'])):
            list(worker.stream_tokens(prefix + [100], 1, [], img_lines=['IMG test\n']))
        self.assertEqual([l.split()[0] for l in worker.proc.stdin.getvalue().splitlines()], ['IMG', 'GEN_S'])
        self.assertEqual(list(worker._last_prompt_arr), prefix + [100])

    def test_input_image_normalized_without_losing_data(self):
        part = {'type': 'input_image', 'image_url': 'data:image/png;base64,AA=='}
        msgs = [{'role': 'user', 'content': [part]}]
        normalized = serve.normalize_messages_for_qwen4(msgs)
        self.assertEqual(normalized[0]['content'][0]['type'], 'image_url')
        self.assertEqual(serve._walk_media_parts(normalized), [('img', 'AA==')])
        self.assertEqual(part['type'], 'input_image')


if __name__ == '__main__':
    unittest.main()
