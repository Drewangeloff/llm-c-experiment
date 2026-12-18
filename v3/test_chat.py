"""Check v3 with the repository model and optionally llm.asm 48feccb (FAST_Q8=1)."""
import argparse
from array import array
import math
from pathlib import Path
import re
import subprocess
import tempfile


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("app", nargs="?", default="./build/v3/llm")
parser.add_argument("model", nargs="?", default="model.asmbin")
parser.add_argument("assembly", nargs="?", help="path to the original Linux asm-llm")
opt = parser.parse_args()


def check(actual, expected, label):
    if actual != expected:
        raise SystemExit(f"{label}: got {actual!r}, expected {expected!r}")


def run(exe, args, stdin=b"", status=0):
    cmd = [exe, "-m", opt.model, "-t", "2", "--print-tokens", *args]
    p = subprocess.run(cmd, input=stdin, capture_output=True, timeout=180)
    check(p.returncode, status, f"{cmd} {p.stderr[-300:]!r}")
    return p


def compare_scores(a, b):
    # Allow for different FP32 reduction and rounding on different CPUs.
    # Test every score, including the low-probability tail, and the direction.
    diff = [abs(x-y) for x, y in zip(a, b)]
    peak, mean = max(diff), sum(diff)/len(diff)
    cosine = sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
    print(f"First-step logits: max abs {peak:.7g}, mean abs {mean:.7g}, cosine {cosine:.9f}")
    if not (peak <= 1e-4 and mean <= 1e-5 and cosine >= 0.999999):
        raise SystemExit("Logits outside tolerance (max 1e-4, mean 1e-5, cosine >= 0.999999)")


def case(name, args, prompts, stdin=b"", scores=False, positions=None):
    def collect(exe):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logits.f32"
            p = run(exe, args + (["--dump-logits", str(path)] if scores else []), stdin)
            values = None
            if scores:
                values = array("f", path.read_bytes())
                check(len(values), 151936, "logit count")
                check(all(map(math.isfinite, values)), True, "finite logits")
            # In interactive mode the REPL prompt precedes the ID label on stderr.
            def ids(label):
                rows = re.findall(label + rb"_TOKENS:([0-9,]*)$", p.stderr, re.M)
                return [list(map(int, row.split(b","))) if row else [] for row in rows]
            check(ids(b"PROMPT"), prompts, f"{name} prompt IDs from {exe}")
            generated = ids(b"GEN")
            check(len(generated), len(prompts), f"{name} turn count from {exe}")
            if positions is not None:
                used = re.findall(rb"\) ctx=(\d+)/\d+$", p.stderr, re.M)
                check(list(map(int, used)), positions, f"{name} cache positions from {exe}")
            return generated, p.stdout, values

    generated, output, values = collect(opt.app)
    if opt.assembly:
        ref, text, baseline = collect(opt.assembly)
        check(generated, ref, f"{name} generated IDs")
        check(output, text, f"{name} decoded bytes")
        if scores:
            compare_scores(values, baseline)
    return generated, output


def wrap(*body, think=False):
    tags = [] if think else [151667, 271, 151668, 271]
    return [151644, 872, 198, *body, 151645, 198, 151644, 77091, 198, *tags]


check(case("arithmetic", ["-p", "What is 2+2?", "-n", "8"],
           [wrap(3838, 374, 220, 17, 10, 17, 30)]),
      ([[17, 488, 220, 17, 284, 220, 19, 13]], b"2 + 2 = 4.\n"), "arithmetic")
check(case("completion", ["--raw", "-p", "The capital of France is", "-n", "1"],
           [[785, 6722, 315, 9625, 374]], scores=True),
      ([[12095]], b" Paris\n"), "raw completion")
check(case("UTF-8", ["--raw", "-p", "  été 中文 123\n    x += 2\t🙂", "-n", "0"],
           [[256, 38783, 72858, 16744, 220, 16, 17, 18, 198, 257, 87, 1421, 220, 17, 197, 145080]]),
      ([[]], b"\n"), "zero generation")
check(case("context limit", ["--tokens", "9707,0,17", "-c", "2", "-n", "0"],
           [[9707, 0]]), ([[]], b"\n"), "clip prompt to context")

question = wrap(3838, 374, 847, 829, 30)
history, text = case("history", ["--chat", "-p", "My name is Alice.", "-n", "4"],
                     [wrap(5050, 829, 374, 29405, 13), question, question],
                     b"\tWhat is my name?  \r\n/clear\nWhat is my name?\n/quit\n",
                     positions=[23, 46, 23])
check([29405 in turn for turn in history], [True, True, False], "remember then clear Alice")
check(len(text.splitlines()), 3, "only replies on stdout")
check(case("modes", ["--chat", "--think", "-c", "80", "-n", "1"],
           [wrap(13048, 0, think=True), wrap(13048, 0)], b"Hi!\n/nothink\nHi!\n/exit\n",
           positions=[13, 17]),
      ([[151667], [9707]], b"<think>\nHello\n"), "thinking and automatic reset")

for seed, expected in [("42", [1479, 271, 13048]), ("17", [1479, 44, 271])]:
    args = ["--tokens", "9707", "--temp", "0.8", "--topp", "0.95", "--seed", seed, "-n", "3"]
    check(case("sampling", args, [[9707]])[0], [expected], f"sample with seed {seed}")

for exe in [opt.app] + ([opt.assembly] if opt.assembly else []):
    run(exe, ["-n"], status=1)
    run(exe, ["--raw", "-p", ""], status=3)
# The pinned assembly parser accepts malformed CSV. Never feed it unsafe IDs.
for bad in ["", "-1", "1,,2", "1,", "151936", "4294967296"]:
    run(opt.app, ["--tokens", bad], status=3)
print("PASS: token IDs, decoding, chat, sampling and errors" +
      (f" vs {opt.assembly}" if opt.assembly else " (fixtures only)"))
