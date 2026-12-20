"""Check continuation IPC against synthetic workers without touching an engine."""
import io
import threading
import unittest
from unittest.mock import Mock, patch

from tools import serve
from tests.test_serve_validation import make_server_ctx


class SampleHistoryTests(unittest.TestCase):
    def worker(self, caps='sample_penalties sample_history delta_prompt'):
        w = serve.EngineWorker.__new__(serve.EngineWorker)
        w.default_mode = 'hybrid'
        w.sampling_enabled = True
        w.pending_img_lines = []
        w.lock = threading.Lock()
        w.proc = Mock(stdin=io.StringIO())
        w.proc.poll.return_value = None
        with patch.object(serve, '_engine_lines', return_value=[f'CAPS {caps}', 'READY']):
            w._wait_for_ready()
        return w

    def test_full_delta_and_prefix_retry_keep_the_same_output_boundary(self):
        worker = self.worker()
        prompt = [42] * 70
        with patch.object(serve, '_engine_lines', side_effect=[
            ['T 77,77', 'DONE 2 20 10 1'],
            ['ERR prefix_mismatch', 'T 12', 'DONE 1 20 0 1'],
            ['T 34', 'DONE 1 20 0 1'],
        ]):
            list(worker.stream_tokens(prompt, 2, [8], seed=3, presence_penalty=1))
            list(worker.stream_tokens(prompt + [77, 77], 1, [8], seed=3,
                                      frequency_penalty=.5, generated_suffix=2))
            list(worker.stream_tokens(prompt, 1, [8], seed=3, presence_penalty=1))
        rows = [s.split() for s in worker.proc.stdin.getvalue().splitlines()]
        self.assertEqual([r[0] for r in rows], ['GEN_SP', 'GEN_DSPC', 'GEN_SPC', 'GEN_DSP'])
        self.assertEqual(rows[1][1:13], rows[2][1:13])
        self.assertEqual(rows[1][11:14], ['2', '8', '70'])
        self.assertEqual(rows[1][-1], '77,77')
        self.assertEqual(len(rows[2][-1].split(',')), 72)

    def test_history_after_automatic_close_and_natural_answer(self):
        for close in (True, False):
            with self.subTest(close=close):
                ctx = make_server_ctx()
                ctx.worker = self.worker()
                ctx.think_close_note_ids = [11, 12]
                first = [100, 100, 101] if close else [ctx.id_think_end, 100, 101]
                with patch.object(serve, '_engine_lines', side_effect=[
                    ['T ' + ','.join(map(str, first)), 'DONE 3 20 10 1'],
                    [f'T {ctx.id_eos}', 'DONE 1 20 0 1'],
                ]):
                    events = list(ctx.stream_reply([42], 20, (3, 0), seed=42, presence_penalty=.5))
                rows = [s.split() for s in ctx.worker.proc.stdin.getvalue().splitlines()]
                self.assertEqual([r[0] for r in rows], ['GEN_SP', 'GEN_SPC'])
                emitted = first + ([11, 12, ctx.id_think_end] if close else [])
                self.assertEqual(int(rows[1][11]), len(emitted))
                self.assertEqual(list(map(int, rows[1][-1].split(','))), [42] + emitted)
                self.assertEqual(events[-1][1]['completion_tokens'], len(emitted) + 1)

    def test_restart_rechecks_capability_before_retrying_images(self):
        w = self.worker()
        previous = w.proc
        previous.stdin = Mock()
        previous.stdin.write.side_effect = BrokenPipeError
        replacement = self.worker('sample_penalties')
        def restart():
            w.proc = replacement.proc
            w._wait_for_ready()
        with patch.object(w, 'start', side_effect=restart), \
             patch.object(serve, '_engine_lines', return_value=['CAPS sample_penalties', 'READY']):
            with self.assertRaisesRegex(RuntimeError, 'sample_history'):
                list(w.stream_tokens([1, 2], 5, [], img_lines=['IMG synthetic\n'],
                                     frequency_penalty=1, generated_suffix=1))
        self.assertEqual(replacement.proc.stdin.getvalue(), '')

    def test_invalid_boundary_and_unsupported_worker_never_send_a_request(self):
        w = self.worker('sample_penalties')
        for count in (-1, 3):
            with self.assertRaises(ValueError):
                list(w.stream_tokens([1, 2], 5, [], presence_penalty=1, generated_suffix=count))
        with self.assertRaisesRegex(RuntimeError, 'sample_history'):
            list(w.stream_tokens([1, 2], 5, [], presence_penalty=1, generated_suffix=1))
        self.assertEqual(w.proc.stdin.getvalue(), '')
