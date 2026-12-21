"""CPU regression for the mmproj GGUF header parser (csrc/kernels_vision.cuh).

The parser lives in a CUDA header; this test extracts the pure-C++ GgufTensor /
Mmproj structs, compiles them with the host compiler, and feeds malformed
fixtures. A truncated or malicious mmproj must fail the parse gracefully (return
false) instead of reading out of bounds or aborting (the original 4-byte 'GGUF'
repro crashed with SIGABRT).
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CSRC = Path(__file__).resolve().parent.parent / "csrc" / "kernels_vision.cuh"


def _extract_parser() -> str:
    text = CSRC.read_text()
    start = text.index("struct GgufTensor {")
    end = text.index("// ---------------------------------------------------------------- elementwise kernels")
    return text[start:end]


HARNESS = r"""
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
namespace qvision {
__PARSER__
}
static bool parse(const char* path) {
    qvision::Mmproj m;
    return m.parse_header(path);
}
int main(int argc, char** argv) {
    // argv[1] = fixture path, argv[2] = expected "ok" or "bad"
    bool got = parse(argv[1]);
    bool want_ok = std::string(argv[2]) == "ok";
    if (got != want_ok) { fprintf(stderr, "parse=%d want_ok=%d\n", got, want_ok); return 1; }
    return 0;
}
"""


@unittest.skipUnless(shutil.which("g++"), "requires host g++")
class VisionMmprojParseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        src = Path(cls.tmp.name) / "harness.cpp"
        src.write_text(HARNESS.replace("__PARSER__", _extract_parser()))
        cls.bin = Path(cls.tmp.name) / "harness"
        r = subprocess.run(["g++", "-std=c++17", "-O1", "-fsanitize=address,undefined",
                            "-fno-sanitize-recover=all", str(src), "-o", str(cls.bin)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise unittest.SkipTest(f"harness compile failed: {r.stderr[-500:]}")

    def _run(self, data: bytes, expect: str):
        f = Path(self.tmp.name) / "fixture.gguf"
        f.write_bytes(data)
        r = subprocess.run([str(self.bin), str(f), expect], capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, f"expect={expect} rc={r.returncode} err={r.stderr[-400:]}")

    def test_four_byte_magic_rejected(self):
        self._run(b"GGUF", "bad")

    def test_truncated_header_rejected(self):
        self._run(b"GGUF" + b"\x03\x00\x00", "bad")

    def test_huge_tensor_count_rejected(self):
        self._run(b"GGUF" + struct.pack("<IQQ", 3, 10**12, 0), "bad")

    def test_huge_string_length_rejected(self):
        # version=3, nt=0, nkv=1, then a key whose length is enormous
        self._run(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 10**12), "bad")

    def test_valid_empty_gguf_accepted(self):
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
        header += b"\x00" * (32 - len(header))  # pad to aligned data base
        self._run(header, "ok")

    def test_tensor_extent_past_eof_rejected(self):
        # one F32 tensor claiming 4 elements but no data bytes after the header
        name = b"v.x"
        body = struct.pack("<IQQ", 3, 1, 0)
        body += struct.pack("<Q", len(name)) + name
        body += struct.pack("<I", 1) + struct.pack("<q", 4)  # nd=1, dim=4
        body += struct.pack("<I", 0) + struct.pack("<Q", 0)  # type F32, off=0
        data = b"GGUF" + body
        data += b"\x00" * ((32 - len(data) % 32) % 32)
        self._run(data, "bad")


if __name__ == "__main__":
    unittest.main()