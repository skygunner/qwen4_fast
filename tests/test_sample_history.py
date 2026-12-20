"""Check continuation IPC against synthetic workers without touching an engine."""
import io
import os
import sys
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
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

    def test_sampled_split_commits_only_kept_draws_and_retries_with_same_seed(self):
        for explicit in (None, -1):
            ctx = make_server_ctx()
            ctx.worker = self.worker('sample_penalties sample_history sample_rng_resume delta_prompt')
            ctx.think_close_note_ids = [11, 12]
            with patch.object(serve, '_engine_lines', side_effect=[
                ['TR 1011 100,101,102,103', 'DONE 4 20 10 1'],
                ['ERR prefix_mismatch', f'TR 1 {ctx.id_eos}', 'DONE 1 20 0 1'],
            ]), patch.object(serve.os, 'urandom', return_value=b'\x01' * 8) as entropy:
                events = list(ctx.stream_reply([42] * 70, 20, (3, .7), seed=explicit, temperature=1))
            rows = [s.split() for s in ctx.worker.proc.stdin.getvalue().splitlines()]
            self.assertEqual([r[0] for r in rows], ['GEN_SPCR', 'GEN_DSPCR', 'GEN_SPCR'])
            self.assertEqual(entropy.call_count, int(explicit is None))
            self.assertEqual(len({r[6] for r in rows}), 1)
            self.assertEqual(rows[0][11:13], ['0', '0'])
            self.assertEqual(rows[1][11:13], ['6', '2'])
            self.assertEqual(rows[1][1:14], rows[2][1:14])
            self.assertEqual(events[0], ('tokens', [100, 101, 102]))
            self.assertEqual(events[-1][1]['completion_tokens'], 7)

    @unittest.skipUnless(shutil.which('g++'), 'needs a C++17 host compiler')
    def test_real_pipe_split_matches_uninterrupted_target_draws(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            binary = str(Path(tmp) / 'sample')
            subprocess.run(['g++', '-std=c++17', '-pthread', '-Icsrc', 'tests/sample_stream_fixture.cpp',
                            '-o', binary], cwd=root, check=True, timeout=60)
            ctx = make_server_ctx()
            ctx.worker = serve.EngineWorker([binary], sampling_enabled=True)
            try:
                def generate(budget):
                    events = ctx.stream_reply([42] * 70, 100, budget, seed=-42, temperature=1)
                    return [t for kind, ids in events if kind == 'tokens' for t in ids]
                baseline = generate(None)
                self.assertEqual(len(baseline), 100)
                if sys.platform.startswith('linux'):
                    self.assertTrue(ctx.worker.cancel_id_supported)
                    for _ in range(3):
                        cancelled = list(ctx.stream_reply([88] * 70, 100, (2, 1), seed=-42,
                                                          temperature=1, peer_closed=lambda: True))
                        self.assertEqual(cancelled, [('cancelled', None)])
                        self.assertIsNone(ctx.worker._last_prompt_arr)
                        # Delayed duplicate from the prior phase cannot cancel a new one.
                        os.write(ctx.worker._cancel_fd, f'{ctx.worker._request_id}\n'.encode())
                        self.assertEqual(generate((9, 1)), baseline)
                for split in (2, 9, 19, 50):
                    self.assertEqual(generate((split, 1)), baseline)
            finally:
                ctx.worker.stop()

    def test_draw_mask_required_and_validated(self):
        for line in ['T 1', 'TR 01 1', 'TR x 1']:
            w = self.worker('sample_penalties sample_history sample_rng_resume')
            with patch.object(serve, '_engine_lines', side_effect=[[line], ['DONE 1']]), \
                    patch.object(w, 'request_cancel'), self.assertRaisesRegex(RuntimeError, 'draw mask'):
                list(w.stream_tokens([1], 1, [], temperature=1, seed=42, rng_offset=0))

    def test_rng_restart_uses_full_prompt_and_validates_offset(self):
        w = self.worker('sample_penalties sample_history sample_rng_resume')
        for bad in (-1, 3):
            with self.assertRaises(ValueError):
                list(w.stream_tokens([1, 2], 2, [], generated_suffix=2, rng_offset=bad))
        w.proc.stdin = Mock()
        w.proc.stdin.write.side_effect = BrokenPipeError
        replacement = self.worker('sample_penalties sample_history sample_rng_resume')
        with patch.object(w, 'start', side_effect=lambda: setattr(w, 'proc', replacement.proc)), \
                patch.object(serve, '_engine_lines', return_value=['TR 1 77', 'DONE 1']):
            list(w.stream_tokens([1, 2], 1, [], seed=99, temperature=1, generated_suffix=2, rng_offset=1))
        row = w.proc.stdin.getvalue().split()
        self.assertEqual((row[0], row[6], row[11:]), ('GEN_SPCR', '99', ['2', '1', '-', '1,2']))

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
