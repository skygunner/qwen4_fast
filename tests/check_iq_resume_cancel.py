"""Offline CUDA acceptance. Run under the shared GPU flock with BINARY and REPO arguments."""
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import serve

MAX_SEQ = 262400
SAMPLE = dict(temperature=0.9, top_p=0.95, top_k=20, seed=42)
MODES = ('nospec', 'dflash2', 'hybrid')


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))


def collect(events):
    ids, mask = [], ''
    for kind, data in events:
        if kind == 'done':
            assert data['completion_tokens'] == len(ids) > 0, data
            return ids, mask, data
        if kind == 'sampled_tokens':
            data, bits = data
            mask += bits
        else:
            assert kind == 'tokens', kind
        ids.extend(data)
    raise RuntimeError('missing DONE')


def resume(ctx, prompt, mode):
    def sample(n, suffix=(), offset=0):
        ids, bits, stats = collect(ctx.worker.stream_tokens(
            prompt + list(suffix), n, ctx.stop_ids, mode=mode, generated_suffix=len(suffix),
            rng_offset=offset, **SAMPLE))
        assert len(ids) == len(bits)
        return dict(ids=ids, mask=bits, stats=stats)

    full = sample(48)
    head = sample(16)
    draws = head['mask'].count('1')
    tail = sample(32, head['ids'], draws)
    control = sample(32, head['ids'], draws)
    reset = sample(32, head['ids'], 0)
    split = head['ids'] + tail['ids']
    # Exercise the server's own offset calculation, including any injected close token.
    phases = []
    original = ctx.worker.stream_tokens

    def capture(ids, n, stops, **kw):
        phase = dict(suffix=ids[len(prompt):], offset=kw['rng_offset'],
                     history=kw['generated_suffix'], limit=n, mask='', ids=[])
        phases.append(phase)
        for kind, data in original(ids, n, stops, **kw):
            if kind == 'sampled_tokens':
                phase['ids'].extend(data[0])
                phase['mask'] += data[1]
            yield kind, data

    with patch.object(ctx.worker, 'stream_tokens', capture):
        reply, _, stats = collect(ctx.stream_reply(prompt, 48, think_budget=(16, 0.9),
                                                    mode=mode, **SAMPLE))
    replay = None
    server_ok = False
    if len(phases) == 2:
        a, b = phases
        offset = a['mask'][:a['limit']].count('1')
        replay = sample(b['limit'], b['suffix'], offset)
        server_ok = (b['history'] == len(b['suffix']) and b['offset'] == offset
                     and reply == b['suffix'] + replay['ids'] and b['mask'] == replay['mask'])
    ok = (len(head['ids']) == 16 and draws > 0 and full['ids'][:16] == head['ids']
          and full['mask'][:16] == head['mask'] and tail['ids'] == control['ids']
          and tail['mask'] == control['mask'] and first_diff(tail['ids'], reset['ids']) is not None
          and server_ok)
    return dict(case='resume', mode=mode, full=full, head=head, tail=tail, control=control,
                reset=reset, draws=draws, first_diff=first_diff(full['ids'], split),
                control_diff=first_diff(tail['ids'], control['ids']),
                reset_diff=first_diff(tail['ids'], reset['ids']), phases=phases,
                reply=reply, stats=stats, replay=replay, server_ok=server_ok, ok=ok)


def cancel(ctx, length, probe, cold):
    worker = ctx.worker
    proc = worker.proc
    prompt = [1000 + length // 1024] + [100 + (i * 73 % 4000) for i in range(length - 1)]
    raw = []
    times = {}
    original = serve._engine_lines

    def observe(proc, on_wait=None):
        times['sent'] = time.monotonic()
        for line in original(proc, on_wait):
            raw.append(line.strip())
            times['last'] = time.monotonic()
            yield line

    def disconnect():
        times['disconnect'] = time.monotonic()
        return True

    # The worker also maps DONE/ERR after disconnect to cancelled. Require the native ACK.
    with patch.object(serve, '_engine_lines', observe):
        events = list(ctx.stream_reply(prompt, 8, mode='hybrid', peer_closed=disconnect, **SAMPLE))
    rid = worker._request_id
    clean = worker._last_prompt_arr is None
    after, _, stats = collect(ctx.stream_reply(probe, 24, mode='nospec', **SAMPLE))
    same = worker.proc is proc and proc.poll() is None
    ack = raw == [f'CANCELLED {rid}']
    elapsed = {k: round((v - times['sent']) * 1000, 3) for k, v in times.items()}
    return dict(case='cancel', length=length, pid=proc.pid, request=rid, raw=raw, events=events,
                elapsed_ms=elapsed, clean=clean, same_process=same, after=after, stats=stats,
                first_diff=first_diff(cold, after), ok=ack and 'disconnect' in times and clean
                and events == [('cancelled', None)] and same and cold == after)


def main(binary, repo):
    iq = repo / 'models/iq3_xxs'
    tok = serve.LightweightQwen4Tokenizer(repo / 'models/tokenizer-compat')
    prompt = tok.encode('<|im_start|>user\nWrite a long story about a violinist lost in a forest.'
                        '<|im_end|>\n<|im_start|>assistant\n<think>\n')
    results = []
    log_path = Path('logs/acceptance.jsonl')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('x') as log:
        def record(**row):
            print(json.dumps(dict(pf=pf, **row)), file=log, flush=True)
            print(pf, row['case'], row.get('length', row.get('mode')), row.get('ok'), flush=True)
            if 'ok' in row:
                results.append(row['ok'])

        for pf in (4096, 8192):
            cmd = [str(binary), '--model', str(iq / 'qwen4_iq.q4iq'), '--ple-gguf',
                   str(iq / 'Qwen4-35B-A3B-ngram-IQ4_NL.gguf'), '--dflash', str(iq / 'dflash2_q4.q4iq'),
                   '--expert-profile', str(repo / 'profiles/expert_profile_q4ep.bin'), '--ple-io', 'ram',
                   '--max-seq', str(MAX_SEQ), '--kv', 'int8', '--kv-resident', '65536',
                   '--vram-reserve-mb', '192', '--pf-chunk', str(pf), '--prefix-cache-slots', '4',
                   '--allow-sampling', '--serve-stdin']
            record(case='config', cmd=cmd, sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                   prompt=prompt, sample=SAMPLE)
            worker = serve.EngineWorker(cmd, sampling_enabled=True)
            try:
                assert worker.cancel_id_supported and worker.sample_rng_supported
                ctx = serve.ServerContext(worker, tok, 'iq', 'high', 48, 'cuda', max_seq=MAX_SEQ)
                cold, _, stats = collect(ctx.stream_reply(prompt, 24, mode='nospec', **SAMPLE))
                record(case='cold', pid=worker.proc.pid, ids=cold, stats=stats)
                for size in (8, 32, 128, 256):
                    record(**cancel(ctx, size * 1024, prompt, cold))
                for mode in MODES:
                    record(**resume(ctx, prompt, mode))
            finally:
                worker.stop()
    return 0 if len(results) == 14 and all(results) else 1


if __name__ == '__main__':
    sys.exit(main(*map(Path, sys.argv[1:])))
