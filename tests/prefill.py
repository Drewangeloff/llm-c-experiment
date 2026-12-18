"""Check batched prompt evaluation against a single-token reference."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--app", default="./llm-fast")
parser.add_argument("--reference", default="./build/llm-single")
parser.add_argument("--model", default="model.asmbin")
opts = parser.parse_args()


def run(app, workers, args, chat):
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "scores.f32"
        cmd = [app, "-m", opts.model, "-t", str(workers), "--print-tokens",
               "--dump-logits", str(dump), *args]
        try:
            p = subprocess.run(cmd, input=chat, capture_output=True, timeout=90)
        except subprocess.TimeoutExpired:
            raise SystemExit(f"Timeout: {cmd}") from None
        if p.returncode or not dump.exists() or dump.stat().st_size != 151936 * 4:
            raise SystemExit(f"{cmd} failed ({p.returncode}): {p.stderr[-300:]!r}")
        ids = re.findall(rb"^GEN_TOKENS:([0-9,]+)$", p.stderr, re.M)
        if len(ids) != (2 if chat else 1) or b"History cleared." in p.stdout:
            raise SystemExit(f"{cmd} missing generation or lost history: {p.stderr!r}")
        return dump.read_bytes(), ids, p.stdout


def compare(workers, args, chat=b""):
    expected = run(opts.reference, 1, args, chat)
    actual = run(opts.app, workers, args, chat)
    for field, a, b in zip(("first-step logits", "generated IDs", "text"), expected, actual):
        if a != b:
            raise SystemExit(f"{field} differ at -t {workers} {args}")


lengths = (1, 2, 3, 4, 5, 7, 8, 9, 17, 31, 32, 33, 65)
for i, n in enumerate(lengths):
    tokens = ",".join(str(9707 + j * 37) for j in range(n))
    # Fill the context exactly on the last case, with no room for another KV row.
    compare((1, 3, 4, 7)[i % 4], ["--tokens", tokens, "-n", "3", "-c", str(max(lengths))])

compare(3, ["--chat", "-n", "5", "-c", "128"],
        b"My name is Alice.\nWhat is my name?\n/quit\n")
print(f"PASS: prefill logits, IDs and text at {len(lengths)} lengths and across two chat turns")
