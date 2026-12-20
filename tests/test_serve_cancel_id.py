"""CPU-only cancellation protocol tests. No listening socket or model."""
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_serve_validation import base_body, make_server_ctx
from tools import serve


CHILD = r'''
import os, select, sys
fd = int(os.environ['QWEN4_CANCEL_FD'])
assert not os.get_blocking(fd)
print('CAPS cancel_id cancel_sigusr1 delta_prompt')
print('READY')
last = 0
for line in sys.stdin:
    if line == 'QUIT\n': break
    if line == 'IMG synthetic\n': continue
    tag, ident, command = line.split(' ', 2)
    assert tag == 'REQ' and int(ident) > last and command.startswith('GEN')
    last = int(ident)
    if command.startswith('GEN_D'):
        print('ERR prefix_mismatch')
        continue
    if command.endswith(' 99\n') or command.endswith(',99\n'):
        print('T 99')
        print('DONE 1')
        continue
    if command.endswith(' 88\n'):
        print('T 88')
    assert select.select([fd], [], [], 2)[0]
    assert os.read(fd, 4096) == (ident + '\n').encode('ascii')
    print('CANCELLED', last + 100)
    print('T 123')
    assert not select.select([sys.stdin, fd], [], [], 0.03)[0]
    if command.endswith(' 77\n'):
        print('DONE 0')
    else:
        if command.endswith(' 88\n'):
            print('CANCEL_STATS', last + 100, '99 10 20 1 prefill_ms=12 decode_ms=34')
            print('CANCEL_STATS', ident, 'nan 100 20 1 prefill_ms=12 decode_ms=34')
            print('CANCEL_STATS', ident, '2 100 20 1 prefill_ms=12 decode_ms=34')
        print('CANCELLED', ident)
'''


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux pass_fds cancellation')
class CancelTests(unittest.TestCase):
    def setUp(self):
        timeout = patch.object(serve, 'ENGINE_READ_TIMEOUT_S', 3)
        timeout.start()
        self.addCleanup(timeout.stop)
        self.worker = serve.EngineWorker([sys.executable, '-I', '-S', '-u', '-c', CHILD])
        self.addCleanup(self.worker.stop)

    def check_next(self):
        events = list(self.worker.stream_tokens([99], 1, []))
        self.assertEqual(events[0], ('tokens', [99]))
        self.assertEqual(events[1][0], 'done')

    @unittest.skipUnless(shutil.which('g++'), 'needs a C++17 host compiler')
    def test_native_pipe_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = str(Path(tmp) / 'cancel')
            subprocess.run(['g++', '-std=c++17', '-Icsrc', 'tests/test_generation_cancel.cpp',
                            '-o', binary], cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)
            subprocess.run([binary], check=True, timeout=5)

    def test_disconnect_before_first_token(self):
        ctx = make_server_ctx()
        ctx.worker = self.worker
        handler = serve.make_handler(ctx)
        handler.disable_nagle_algorithm = False  # AF_UNIX has no TCP_NODELAY.
        for path in ('/v1/chat/completions', '/v1/messages', '/v1/responses'):
            for stream in (False, True):
                conn, peer = socket.socketpair()
                with self.subTest(path=path, stream=stream), conn, peer:
                    body = json.dumps(dict(base_body(path), stream=stream)).encode()
                    peer.sendall(f'POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n'
                                 f'Content-Length: {len(body)}\r\n\r\n'.encode() + body)
                    before = self.worker._request_id
                    probe = handler._peer_closed

                    def disconnect(h):
                        if self.worker.lock.locked():
                            peer.close()
                        return probe(h)

                    with patch.object(handler, 'log_message'), patch.object(handler, '_peer_closed', disconnect):
                        handler(conn, ('127.0.0.1', 1), SimpleNamespace(server_port=80))
                    self.assertEqual(self.worker._request_id, before + 1)
                    self.assertEqual(ctx.last_finish_reason, 'cancelled')
                    self.assertFalse(self.worker.lock.locked())
                    self.check_next()

    def test_budgeted_disconnect_racing_normal_completion(self):
        ctx = make_server_ctx()
        ctx.worker = self.worker
        events = list(ctx.stream_reply([77], 20, (3, 0), peer_closed=lambda: True))
        self.assertEqual(events, [('cancelled', None)])
        self.assertEqual(self.worker._request_id, 1)
        self.check_next()

    def test_generator_close_images_and_delta_retry(self):
        stats = {}
        gen = self.worker.stream_tokens([88], 5, [], img_lines=['IMG synthetic\n'], drain_stats=stats)
        self.assertEqual(next(gen), ('tokens', [88]))
        gen.close()
        self.assertEqual(stats, dict(completion_tokens=2, prefill_tps=100, decode_tps=20,
                                     avg_accept=1, prefill_ms=12, decode_ms=34))
        self.check_next()
        prompt = [99] * 70
        for _ in range(2):
            self.assertEqual(list(self.worker.stream_tokens(prompt, 1, []))[0], ('tokens', [99]))
        self.assertEqual(self.worker._request_id, 5)

    def test_restart_legacy_and_failed_spawn(self):
        self.assertFalse(os.get_blocking(self.worker._cancel_fd))
        old = os.fstat(self.worker._cancel_fd).st_ino
        self.worker.cmd[-1] = "print('READY'); assert input().startswith('GEN '); print('T 99'); print('DONE 1'); input()"
        self.worker.start()
        self.assertNotEqual(old, os.fstat(self.worker._cancel_fd).st_ino)
        self.check_next()
        self.worker.stop()
        count = len(os.listdir('/proc/self/fd'))
        with patch.object(serve.subprocess, 'Popen', side_effect=OSError), self.assertRaises(OSError):
            self.worker.start()
        self.assertEqual(len(os.listdir('/proc/self/fd')), count)
