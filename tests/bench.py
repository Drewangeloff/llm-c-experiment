"""Paired end-to-end checks on the same model, input and worker settings."""
import argparse
import os
import re
import statistics
import subprocess
import time


def run(exe, model, workers, args):
    command = [exe, "-m", model, "-t", str(workers), *args]
    start = time.perf_counter()
    p = subprocess.run(command, capture_output=True, timeout=180)
    seconds = time.perf_counter() - start
    if p.returncode:
        raise SystemExit(f"{command} failed ({p.returncode}): {p.stderr[:300]!r}")
    return p, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", help="llm.asm with text and thread support")
    parser.add_argument("--app", default="./llm-fast")
    parser.add_argument("--model", default="model.asmbin")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=64)
    opts = parser.parse_args()
    if opts.rounds < 1 or not 1 <= opts.tokens <= 2048 or min(opts.threads) < 1:
        parser.error("require positive rounds, workers and 1..2048 generated tokens")
    engines = [opts.assembly, opts.app]
    for exe in engines:
        print(f"{exe}: {os.path.getsize(exe):,} bytes")
    cases = [
        ("generation", ["--tokens", "9707", "--print-tokens", "-n", str(opts.tokens)]),
        ("chat", ["-p", "What is 2+2?", "-n", "8"]),
    ]
    print(f"One warm-up, median of {opts.rounds} runs per setting, including startup")
    for name, args in cases:
        expected = None
        for workers in opts.threads:
            samples = [[], []]
            for i in range(opts.rounds + 1):
                # Alternate order so neither engine always runs first.
                for k in (0, 1) if i % 2 else (1, 0):
                    p, seconds = run(engines[k], opts.model, workers, args)
                    output = p.stdout
                    if name == "generation":
                        match = re.search(rb"GEN_TOKENS:\s*([0-9,]+)", p.stderr)
                        if not match or len(match[1].split(b",")) != opts.tokens:
                            raise SystemExit(f"{engines[k]}: missing IDs or early EOS")
                        output = match[1]
                    elif output.strip() != b"2 + 2 = 4.":
                        raise SystemExit(f"{engines[k]}: unexpected reply {output!r}")
                    if expected is None:
                        expected = output
                    if output != expected:
                        raise SystemExit(f"{engines[k]}: {name} changed at -t {workers}")
                    if i:
                        samples[k].append(seconds)
            asm, c = map(statistics.median, samples)
            rates = (f" | {opts.tokens/asm:.2f} vs {opts.tokens/c:.2f} tok/s"
                     if name == "generation" else "")
            print(f"{name} -t {workers}: asm {asm:.4f}s, C {c:.4f}s"
                  f" | C {asm/c:.1%} of asm throughput{rates}", flush=True)


if __name__ == "__main__":
    main()
