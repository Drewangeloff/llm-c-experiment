"""Run the original five OS parity prompts through the Linux engines."""
from pathlib import Path
import ast
import re
import subprocess
import sys

app, asm, model, harness = sys.argv[1:]
source = ast.parse(Path(harness).read_text())
cases = next(ast.literal_eval(node.value) for node in ast.walk(source)
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
             and node.targets[0].id == "prompts")
assert len(cases) == 5


def generate(program):
    args = [program, "-m", model, "-p", prompt, "-n", str(count), "-t", "2", "--print-tokens"]
    if think:
        args.append("--think")
    run = subprocess.run(args, capture_output=True, check=True, timeout=360)
    ids = re.findall(rb"(?:PROMPT|GEN)_TOKENS:([0-9,]+)", run.stderr)
    if len(ids) != 2:
        raise SystemExit(f"Missing markers from {program} on {name}")
    return ids[0], ids[1], run.stdout


for name, prompt, count, think in cases:
    reference = generate(asm)
    actual = generate(app)
    for label, a, b in zip(("prompt IDs", "generated IDs", "text"), actual, reference):
        if a != b:
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise SystemExit(f"{name} {label} at byte {at}: {a[at:at+32]!r} vs {b[at:at+32]!r}")
    print(f"PASS: {name} matched prompt, all {1+actual[1].count(b',')} generated IDs and bytes", flush=True)
