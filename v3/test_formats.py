"""Expand the pinned Q8_0 v2 file to v1, then compare both with the C engine."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def expand(src, dst):
    # Treat the header's two float fields as raw bits. Only version, flags,
    # block offsets, layer stride and file length need to change.
    header = struct.Struct("<16I8Q")
    h = list(header.unpack(src.read(header.size)))
    magic, version, dim, ff, layers, heads, kv_heads, head, vocab = h[:9]
    if (magic, version, h[15]) != (0x4C4D5341, 2, 7):
        raise ValueError("expected the Qwen3 Q8_0 v2 checkpoint")
    q, kv = heads*head, kv_heads*head
    h[1], h[15] = 1, 3
    dst.seek(header.size)
    dst.write(src.read(h[17]-header.size))  # unchanged tokenizer

    def matrix(rows, cols):
        # Stream one row at a time. Copy its signed weights verbatim and
        # widen every 32-weight block's trailing scale without requantizing.
        half = struct.Struct(f"<{cols}s{cols//32}e")
        full = struct.Struct(f"<{cols}s{cols//32}f")
        for _ in range(rows):
            dst.write(full.pack(*half.unpack(src.read(half.size))))

    matrix(vocab, dim)
    h[18] = dst.tell()
    for _ in range(layers):
        start = dst.tell()
        dst.write(src.read(8*(dim+head)))  # RMSNorm weights
        matrix(q+2*kv, dim)
        matrix(dim, q)
        matrix(2*ff, dim)
        matrix(dim, ff)
        h[19] = dst.tell()-start
    h[20] = dst.tell()
    dst.write(src.read(4*dim))
    if src.tell() != h[21] or src.read(1):
        raise ValueError("incorrect v2 file length")
    h[21] = dst.tell()
    dst.seek(0)
    dst.write(header.pack(*h))
    return vocab


def check(app, model, tmp):
    v1 = tmp / "v1.asmbin"
    with open(model, "rb") as src, v1.open("wb") as dst:
        vocab = expand(src, dst)
    dump = tmp / "scores.f32"

    def run(path, status=0):
        cmd = [app, "-m", path, "-t", "2", "--raw", "-p", "The capital of France is",
               "-n", "1", "--dump-logits", dump]
        p = subprocess.run(cmd, capture_output=True, timeout=180)
        if p.returncode != status:
            raise SystemExit(f"{path}: exit {p.returncode}, stderr {p.stderr[-256:]!r}")
        if not status:
            scores = dump.read_bytes()
            dump.unlink()
            if p.stdout != b" Paris\n" or len(scores) != 4*vocab:
                raise SystemExit(f"{path}: unexpected answer or logit count")
            return scores

    if run(model) != run(v1):
        raise SystemExit("FP16 and expanded FP32 scales produced different logits")
    with v1.open("r+b") as f:
        f.truncate(v1.stat().st_size-1)
    run(v1, 2)
    print(f"PASS: v1 and v2 generated identical text and {vocab:,} bit-exact logits. Truncated v1 rejected.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(*sys.argv[1:], Path(tmp))
