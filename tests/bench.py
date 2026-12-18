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
    parser.add_argument("--previous", help="earlier C executable for a same-machine comparison")
    parser.add_argument("--prefill-asm", help="optional assembly build with tiled prefill")
    parser.add_argument("--model", default="model.asmbin")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=64)
    opts = parser.parse_args()
    if opts.rounds < 1 or not 1 <= opts.tokens <= 2048 or min(opts.threads) < 1:
        parser.error("require positive rounds, workers and 1..2048 generated tokens")
    engines = [("asm", opts.assembly), ("C", opts.app)]
    if opts.previous:
        engines.append(("prior C", opts.previous))
    if opts.prefill_asm:
        engines.append(("tiled asm", opts.prefill_asm))
    for label, exe in engines:
        print(f"{label} {exe}: {os.path.getsize(exe):,} bytes")
    prompt = ",".join(str(9707 + 37*i) for i in range(64))
    cases = [
        ("prompt", ["--tokens", prompt, "--print-tokens", "-n", "1"]),
        ("generation", ["--tokens", "9707", "--print-tokens", "-n", str(opts.tokens)]),
        ("chat", ["-p", "What is 2+2?", "-n", "8"]),
    ]
    print(f"One warm-up, median of {opts.rounds} runs per setting, including startup")
    for name, args in cases:
        expected = None
        for workers in opts.threads:
            samples = [[] for _ in engines]
            for i in range(opts.rounds + 1):
                # Rotate execution order across the timed rounds.
                for j in range(len(engines)):
                    k = (i + j) % len(engines)
                    label, exe = engines[k]
                    p, seconds = run(exe, opts.model, workers, args)
                    output = p.stdout
                    if name != "chat":
                        match = re.search(rb"GEN_TOKENS:\s*([0-9,]+)", p.stderr)
                        if not match or len(match[1].split(b",")) != int(args[-1]):
                            raise SystemExit(f"{label}: missing IDs or early EOS")
                        output = match[1]
                    elif output.strip() != b"2 + 2 = 4.":
                        raise SystemExit(f"{label}: unexpected reply {output!r}")
                    if expected is None:
                        expected = output
                    if output != expected:
                        raise SystemExit(f"{label}: {name} changed at -t {workers}")
                    if i:
                        samples[k].append(seconds)
            times = list(map(statistics.median, samples))
            results = []
            for (label, _), seconds in zip(engines, times):
                rate = f" ({opts.tokens/seconds:.2f} tok/s)" if name == "generation" else ""
                results.append(f"{label} {seconds:.4f}s{rate}")
            print(f"{name} -t {workers}: " + ", ".join(results) +
                  f" | C {times[0]/times[1]:.1%} of asm throughput", flush=True)


if __name__ == "__main__":
    main()
