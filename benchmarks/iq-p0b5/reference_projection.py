#!/usr/bin/env python3
"""Offline, independent high-precision projection reference for Q4IQ matrices.

The reference evaluates the stored quantized weights and captured BF16 input.
For a single input row, math.fsum independently verifies every FP64 dot.
Unsupported formats raise an error. NumPy is required only by this tool.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np

# Packed Q4IQ v1 header and tensor directory (model_format_iq.hpp).
HEADER = struct.Struct('<QIIQQ')
ENTRY = struct.Struct('<128sQQII4q')
MAGIC = 0x31514934514E434E
# GGML type -> (elements per block, bytes per block).
BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34), 30: (1, 2)}


def bf16_to_float(bits):
    return (np.asarray(bits, dtype='<u2').astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def bf16_round(values):
    # Round to nearest, ties to even, matching __float2bfloat16_rn.
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bf16_to_float(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16))
    if not np.isfinite(rounded).all():
        raise ValueError('Nonfinite BF16-rounded value')
    return rounded


def decode_matrix(data, gtype, n, k):
    if gtype not in BLOCKS:
        raise ValueError(f'Unsupported GGML type {gtype}')
    block, size = BLOCKS[gtype]
    if n <= 0 or k <= 0 or k % block or len(data) != n * (k // block) * size:
        raise ValueError('Invalid matrix shape or byte count')
    if gtype in (0, 1):
        out = np.frombuffer(data, dtype='<f4' if gtype == 0 else '<f2').astype(np.float64)
    elif gtype == 30:
        out = bf16_to_float(np.frombuffer(data, dtype='<u2'))
    else:
        raw = np.frombuffer(data, dtype=np.uint8).reshape(-1, size)
        # Both formats store a binary16 scale. Q8_0 stores signed integers,
        # while Q4_0 stores biased nibbles, lower half then upper half.
        scale = raw[:, :2].copy().view('<f2').astype(np.float64)
        if gtype == 8:
            q = raw[:, 2:].view(np.int8).astype(np.float64)
        else:
            nibble = raw[:, 2:]
            q = np.concatenate((nibble & 15, nibble >> 4), axis=1).astype(np.float64) - 8
        out = scale * q
    out = out.reshape(n, k)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite matrix')
    return out


def load_matrix(path, name):
    path = Path(path)
    with path.open('rb') as f:
        magic, version, count, data_offset, total = HEADER.unpack(f.read(HEADER.size))
        if (magic != MAGIC or version != 1 or total != path.stat().st_size
                or HEADER.size + count * ENTRY.size > data_offset or data_offset > total):
            raise ValueError('Invalid Q4IQ directory')
        found = []
        for _ in range(count):
            key, offset, size, gtype, ndim, n, k, _, _ = ENTRY.unpack(f.read(ENTRY.size))
            if key.rstrip(b'\0').decode() == name:
                found.append((offset, size, gtype, ndim, n, k))
        if len(found) != 1:
            raise ValueError('Expected one named tensor')
        offset, size, gtype, ndim, n, k = found[0]
        if ndim != 2 or gtype not in BLOCKS or not data_offset <= offset <= total or size > total - offset:
            raise ValueError('Unsupported or out-of-bounds matrix')
        block, block_bytes = BLOCKS[gtype]
        if n <= 0 or k <= 0 or k % block or size != n * (k // block) * block_bytes:
            raise ValueError('Invalid tensor dimensions or size')
        f.seek(offset)
        data = f.read(size)
    metadata = dict(name=name, shape=[n, k], ggml_type=gtype, offset=offset,
                    bytes=size, sha256=hashlib.sha256(data).hexdigest())
    return decode_matrix(data, gtype, n, k), metadata


def project(weight, x, check_fsum=False):
    weight = np.asarray(weight, dtype=np.float64)
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if (weight.ndim != 2 or not weight.size or x.ndim != 2 or not x.shape[0]
            or x.shape[1] != weight.shape[1] or not np.isfinite(x).all()
            or not np.isfinite(weight).all()):
        raise ValueError('Invalid projection operands')
    ref = x @ weight.T
    if check_fsum:
        # Independent of BLAS accumulation order, including cancellation in a dot.
        exact = np.array([[math.fsum(float(a) * float(b) for a, b in zip(row, w))
                           for w in weight] for row in x])
        if not np.allclose(ref, exact, rtol=1e-12, atol=1e-10):
            raise ValueError('Independent FP64 sums disagree')
        ref = exact
    return ref


def error(actual, reference):
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if a.shape != r.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(r).all():
        raise ValueError('Invalid comparison')
    delta = a - r
    norm = np.linalg.norm(r)
    return dict(elements=int(r.size), relative_l2=float(np.linalg.norm(delta) / norm) if norm else None,
                rmse=float(np.sqrt(np.mean(delta * delta))), max_abs=float(np.max(abs(delta))))


def self_test():
    q = np.arange(-16, 16, dtype=np.int8)
    block = struct.pack('<e', 0.125) + q.tobytes()
    offset = HEADER.size + ENTRY.size
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'tiny.q4iq'
        path.write_bytes(HEADER.pack(MAGIC, 1, 1, offset, offset + len(block))
                         + ENTRY.pack(b'L0.test', offset, len(block), 8, 2, 1, 32, 0, 0) + block)
        w, metadata = load_matrix(path, 'L0.test')
        assert np.array_equal(w[0], q.astype(np.float64) / 8)
        assert project(w, np.ones((1, 32)), True)[0, 0] == -2
        assert metadata['bytes'] == 34
    q4 = struct.pack('<e', .25) + bytes(range(16))
    w = decode_matrix(q4, 2, 1, 32)[0]
    assert np.array_equal(w[:16], (np.arange(16) - 8) / 4) and np.all(w[16:] == -2)
    assert np.array_equal(bf16_round([0., 1., -1., 1 + 2**-8, 1 + 3 * 2**-8]),
                          [0., 1., -1., 1., 1 + 2**-6])
    assert np.array_equal(decode_matrix(struct.pack('<2f', 1.5, -3), 0, 1, 2), [[1.5, -3.]])
    assert np.array_equal(decode_matrix(struct.pack('<2e', 1.5, -3), 1, 1, 2), [[1.5, -3.]])
    assert np.array_equal(decode_matrix(struct.pack('<2H', 0x3fc0, 0xc040), 30, 1, 2), [[1.5, -3.]])
    try:
        decode_matrix(block[:-1], 8, 1, 32)
    except ValueError:
        pass
    else:
        raise AssertionError('Truncated Q8_0 block was accepted')
    print('PASS Q8_0/Q4_0/F32/F16/BF16 decode, FP64 dots, BF16 rounding and truncated-block rejection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--tensor')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not all((args.model, args.tensor, args.input, args.output)):
        parser.error('supply --self-test or all of --model/--tensor/--input/--output')
    w, metadata = load_matrix(args.model, args.tensor)
    raw_input = args.input.read_bytes()
    if not raw_input or len(raw_input) % (2 * w.shape[1]):
        raise ValueError('Input must contain complete BF16 rows')
    x = bf16_to_float(np.frombuffer(raw_input, dtype='<u2')).reshape(-1, w.shape[1])
    reference = project(w, x, check_fsum=len(x) == 1)
    rounded_reference = project(bf16_round(w), x, check_fsum=len(x) == 1)
    metadata.update(input_shape=list(x.shape), input_sha256=hashlib.sha256(raw_input).hexdigest(),
                    reference='stored weights and captured BF16 input, FP64 dot', fsum_checked=len(x) == 1)
    with args.output.open('xb') as output:
        np.savez(output, reference=reference, rounded_weight_reference=rounded_reference,
                 metadata=json.dumps(metadata))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
