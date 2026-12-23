"""CPU-only coverage of budgeted generation at the HTTP and worker boundaries."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import Mock, patch

from tools import serve
from tests.test_serve_bodyless import wire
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

    def test_automatic_close_preserves_explicit_temperature_on_all_apis(self):
        for path in ('/v1/chat/completions', '/v1/messages', '/v1/responses'):
            for reserve in (0, 64):
                for explicit in (False, True):
                    with self.subTest(path=path, reserve=reserve, explicit=explicit), redirect_stderr(io.StringIO()):
                        ctx = self.looping_ctx()
                        ctx.thinking_answer_reserve = reserve
                        body = dict(base_body(path), thinking_budget=0)
                        body['max_output_tokens' if path.endswith('responses') else 'max_tokens'] = 128
                        if explicit:
                            body['temperature'] = 1.0
                        self.assertEqual(post(ctx, path, body)[0], 200)
                        calls = ctx.worker.stream_tokens.call_args_list
                        self.assertEqual([c.kwargs['temperature'] for c in calls], [1.0, 1.0 if explicit else 0.7])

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

    def test_loop_guard_drain_stats_preserve_native_count_boundary(self):
        for native_count in (96, 100):
            with self.subTest(native_count=native_count), redirect_stderr(io.StringIO()):
                ctx = self.looping_ctx()
                ctx.thinking_answer_reserve = 0
                ctx.worker = Mock(spec=serve.EngineWorker)

                def generate(prompt, count, *args, **kwargs):
                    if prompt[-1] == ctx.id_think_end:
                        yield 'tokens', [ord('a')] * count
                        yield 'done', dict(completion_tokens=count, prefill_ms=10, decode_ms=20, avg_accept=1)
                    else:
                        try:
                            for _ in range(count):
                                yield 'tokens', [ord('x')]
                        finally:
                            kwargs['drain_stats'].update(completion_tokens=native_count, prefill_ms=30,
                                                         decode_ms=40, avg_accept=2)

                ctx.worker.stream_tokens.side_effect = generate
                events = list(ctx.stream_reply([1], 128, starts_in_think=True))
                stats = events[-1][1]
                self.assertEqual(stats['completion_tokens'], 128)
                self.assertEqual(stats['injected_tokens'], 1)
                first = stats['phase_details'][0]
                if native_count == 96:
                    self.assertTrue(stats['timing_complete'])
                    self.assertEqual(stats['timed_tokens'], 127)
                    self.assertEqual(stats['decode_ms'], 60)
                    self.assertEqual(first['decode_ms'], 40)
                else:
                    self.assertFalse(stats['timing_complete'])
                    self.assertEqual(stats['untimed_tokens'], 96)
                    self.assertEqual(stats['timed_tokens'], 31)
                    self.assertEqual(first['native_tokens'], 100)
                    self.assertEqual(first['native_decode_ms'], 40)
                    self.assertNotIn('decode_ms', stats)
                    self.assertNotIn('decode_ms', first)

    def test_phase_stats_missing_warns_only_for_genuine_gaps(self):
        # native_count=100: loop-guard overshoot is an expected exclusion (native_* timing
        #   recorded) -> timing_complete False but NO phase_stats_missing warning.
        # native_count=96: no overshoot, but the answer phase returns empty stats -> a genuine
        #   missing-stats gap -> the warning fires.
        for native_count, expect_warn in ((100, False), (96, True)):
            with self.subTest(native_count=native_count), redirect_stderr(io.StringIO()) as log:
                ctx = self.looping_ctx()
                ctx.thinking_answer_reserve = 0
                ctx.worker = Mock(spec=serve.EngineWorker)

                def generate(prompt, count, *args, **kwargs):
                    if prompt[-1] == ctx.id_think_end:
                        yield 'tokens', [ord('a')] * count
                        yield 'done', ({} if native_count == 96 else
                                       dict(completion_tokens=count, prefill_ms=10, decode_ms=20, avg_accept=1))
                    else:
                        try:
                            for _ in range(count):
                                yield 'tokens', [ord('x')]
                        finally:
                            kwargs['drain_stats'].update(completion_tokens=native_count, prefill_ms=30,
                                                         decode_ms=40, avg_accept=2)

                ctx.worker.stream_tokens.side_effect = generate
                events = list(ctx.stream_reply([1], 128, starts_in_think=True))
                stats = events[-1][1]
                self.assertFalse(stats['timing_complete'])
                if expect_warn:
                    self.assertIn('phase_stats_missing', log.getvalue())
                else:
                    self.assertNotIn('phase_stats_missing', log.getvalue())
                    self.assertEqual(stats['phase_details'][0]['native_tokens'], 100)

    def test_cumulative_counters_feed_prometheus(self):
        ctx = make_server_ctx()
        ctx.begin_request()
        ctx.end_request(100, {"completion_tokens": 20, "prefill_ms": 50, "decode_ms": 200, "avg_accept": 3.0}, "stop")
        ctx.begin_request()
        ctx.end_request(50, {"completion_tokens": 10, "prefill_ms": 25, "decode_ms": 100}, "stop")
        self.assertEqual(ctx.prompt_tokens_total, 150)
        self.assertEqual(ctx.completion_tokens_total, 30)
        self.assertEqual(ctx.decode_total, 28)            # (20-1) + (10-1)
        self.assertAlmostEqual(ctx.prompt_seconds_total, 0.075)
        self.assertAlmostEqual(ctx.completion_seconds_total, 0.3)
        text = ctx.get_prometheus_metrics()
        self.assertIn("llamacpp:prompt_tokens_total 150", text)
        self.assertIn("llamacpp:tokens_predicted_total 30", text)
        self.assertIn("# TYPE llamacpp:prompt_tokens_total counter", text)

    def test_growing_answer_tail_diagnostic_only(self):
        prefix = '    value = "'
        text = '\n'.join(prefix + 'x' * i + '"' for i in range(32, 64)) + '\npartial'
        self.assertEqual(serve.growing_answer_tail(text), 31)
        self.assertEqual(serve.growing_answer_tail('\n'.join('    values.append(%d)' % i for i in range(100))), 0)
        ctx = make_server_ctx()
        ctx.thinking_answer_reserve = 0
        ctx.thinking_loop_guard = True
        ids = [ctx.id_think_end] + list(map(ord, text))
        def generate(*args, **kwargs):
            yield 'tokens', ids
            yield 'done', {'completion_tokens': len(ids)}
        ctx.worker.stream_tokens = generate
        with redirect_stderr(io.StringIO()) as log:
            events = list(ctx.stream_reply([1], len(ids), starts_in_think=True))
        self.assertEqual(events[0][1], ids)
        self.assertIn('growing_answer_tail', log.getvalue())
        self.assertNotIn(prefix, log.getvalue())

    def test_repeated_answer_tail_early_stops(self):
        ctx = make_server_ctx()
        ctx.thinking_loop_guard = True
        ctx.answer_loop_guard = True

        def generate(prompt, count, *args, **kwargs):
            yield 'tokens', [ctx.id_think_end]
            for _ in range(count):
                yield 'tokens', [42]
            yield 'done', {'completion_tokens': count + 1}

        ctx.worker.stream_tokens = generate
        with redirect_stderr(io.StringIO()) as log:
            events = list(ctx.stream_reply([1], 4096, starts_in_think=True))
        yielded = sum(len(p) for t, p in events if t == 'tokens')
        self.assertLess(yielded, 4096)          # cut well before the limit
        self.assertGreaterEqual(yielded, 512)   # conservative threshold honoured
        self.assertIn('repeated_answer_tail_early_stop', log.getvalue())

    def test_normal_answer_not_early_stopped(self):
        ctx = make_server_ctx()
        ctx.thinking_loop_guard = True
        ctx.answer_loop_guard = True
        ids = [ctx.id_think_end] + [1000 + (i % 977) for i in range(2048)]

        def generate(prompt, count, *args, **kwargs):
            yield 'tokens', ids
            yield 'done', {'completion_tokens': len(ids)}

        ctx.worker.stream_tokens = generate
        with redirect_stderr(io.StringIO()) as log:
            events = list(ctx.stream_reply([1], len(ids), starts_in_think=True))
        self.assertEqual(events[0][1], ids)     # non-repeating output is not cut
        self.assertNotIn('early_stop', log.getvalue())

    def test_repeated_answer_guard_disabled_warns_at_limit(self):
        ctx = make_server_ctx()
        ctx.thinking_loop_guard = True
        ctx.answer_loop_guard = False
        ids = [ctx.id_think_end] + [42] * 2047

        def generate(*args, **kwargs):
            yield 'tokens', ids
            yield 'done', {'completion_tokens': len(ids)}

        ctx.worker.stream_tokens = generate
        with redirect_stderr(io.StringIO()) as log:
            events = list(ctx.stream_reply([1], len(ids), starts_in_think=True))
        self.assertEqual(events[0][1], ids)     # guard off -> no truncation
        self.assertIn('repeated_answer_tail', log.getvalue())
        self.assertNotIn('early_stop', log.getvalue())

    def test_nonstream_disconnect_closes_worker_without_sending_success(self):
        for path in ('/v1/chat/completions', '/v1/messages', '/v1/responses'):
            ctx = make_server_ctx()
            closed = []

            def generate(*args, **kwargs):
                try:
                    yield 'tokens', [65, 66]
                    yield 'tokens', [67]
                    self.fail('resumed after disconnect')
                finally:
                    closed.append(True)

            ctx.worker.stream_tokens = generate
            handler = serve.make_handler(ctx)
            data = json.dumps(base_body(path)).encode()
            request = f'POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(data)}\r\n\r\n'.encode() + data
            with self.subTest(path=path), patch.object(serve, 'make_handler', return_value=handler), \
                    patch.object(handler, '_peer_closed', side_effect=[False, True]):
                self.assertEqual(wire(ctx, request), b'')
                self.assertEqual(closed, [True])
                self.assertEqual((ctx.requests_total, ctx.active_requests), (1, 0))
                self.assertEqual((ctx.last_finish_reason, ctx.last_stop_reason), ('cancelled', 'client_disconnect'))
                self.assertEqual(ctx.last_completion_tokens, 2)
                self.assertIs(ctx.last_timing_complete, False)

    def test_early_stop_omits_rates_and_clears_previous_telemetry(self):
        for path in ('/v1/chat/completions', '/v1/messages'):
            for stream in (False, True):
                ctx = make_server_ctx()
                body = dict(base_body(path), reasoning_effort='off', stream=stream)
                body['stop' if path.endswith('completions') else 'stop_sequences'] = ['ok']
                ctx.last_decode_tps = 10.0
                handler = serve.make_handler(ctx)
                events = []
                with self.subTest(path=path, stream=stream), redirect_stderr(io.StringIO()) as log, \
                        patch.object(serve, 'make_handler', return_value=handler), \
                        patch.object(handler, '_send_sse', lambda self, obj: events.append(obj) or True), \
                        patch.object(handler, '_send_sse_event', lambda self, name, obj: events.append(obj) or True), \
                        patch.object(serve, 'probe_gpu_memory', return_value={}):
                    code, response, _ = post(ctx, path, body)
                    self.assertEqual(code, 200)
                    self.assertIn('prefill=n/a tok/s decode=n/a tok/s accept=n/a', log.getvalue())
                    if path.endswith('completions'):
                        t = (events[-1] if stream else response)['timings']
                        self.assertFalse({'prefill_tokens_per_second', 'decode_tokens_per_second', 'spec_avg_accept'} & t.keys())
                        self.assertIs(t['timing_complete'], False)
                        self.assertEqual((t['timed_tokens'], t['untimed_tokens'], t['completion_tokens']), (0, 2, 2))
                    snap = ctx.get_telemetry()
                    self.assertEqual(snap['last_completion_tokens'], 2)
                    self.assertIs(snap['last_timing_complete'], False)
                    self.assertFalse({'last_decode_tps', 'last_prefill_tps', 'last_avg_accept'} & snap.keys())

    def test_anthropic_sse_close_failure_cannot_leak_active_request(self):
        ctx = make_server_ctx()
        handler = Mock()
        handler._peer_closed.return_value = False
        gen = Mock()
        gen.__iter__ = Mock(return_value=iter([('tokens', [65])]))
        gen.close.side_effect = RuntimeError('close failed')
        ctx.worker.stream_tokens = Mock(return_value=gen)
        body = dict(base_body('/v1/messages'), reasoning_effort='off', stream=True, stop_sequences=['A'])
        with self.assertRaisesRegex(RuntimeError, 'close failed'):
            serve.make_handler(ctx)._handle_anthropic_messages(handler, body)
        self.assertEqual((ctx.requests_total, ctx.active_requests), (1, 0))
        gen.close.assert_called_once()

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

    def test_unsigned_seed_on_full_delta_and_retry_commands(self):
        worker = serve.EngineWorker.__new__(serve.EngineWorker)
        worker.default_mode = 'hybrid'
        worker.sampling_enabled = worker.sample_penalties_supported = worker.delta_prompt_supported = True
        worker.lock = serve.threading.Lock()
        worker.proc = Mock()
        worker.proc.poll.return_value = None
        prefix = list(range(100))
        for penalty in (0, 1):
            for seed in (-1, -(2**63), 0, 2**64 - 1):
                with self.subTest(seed=seed, penalty=penalty):
                    worker.proc.stdin = io.StringIO()
                    worker._last_prompt_arr = serve._prompt_to_i64_array(prefix)
                    lines = iter(['ERR prefix_mismatch', 'T 10', 'DONE 1 10 0 1'])
                    with patch.object(serve, '_engine_lines', return_value=lines):
                        list(worker.stream_tokens(prefix + [100], 1, [], seed=seed, img_lines=[], presence_penalty=penalty))
                    commands = [line.split() for line in worker.proc.stdin.getvalue().splitlines()]
                    self.assertEqual([c[0] for c in commands], ['GEN_DSP', 'GEN_SP'] if penalty else ['GEN_DS', 'GEN_S'])
                    self.assertEqual([c[6] for c in commands], [str(seed % (1 << 64))] * 2)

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
