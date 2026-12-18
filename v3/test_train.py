"""Model-free tests for train.c. Optionally pass the original asm-gpt-train."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def call(*args, reject=False):
    p = subprocess.run(args, capture_output=True, timeout=60)
    if reject:
        assert p.returncode == 1, (args, p.returncode, p.stderr)
    elif p.returncode:
        raise RuntimeError((args, p.returncode, p.stderr))
    return p.stdout


def read(path, name, fmt="f"):
    buf = (path / (name + ".bin")).read_bytes()
    return list(struct.unpack(f"<{len(buf)//4}{fmt}", buf))


def finite_differences(root, exe, corpus):
    """Independently implement a tiny 2-layer forward pass in Python doubles."""
    out = root / "tiny"
    call(exe, "--data", corpus, "--dim", "8", "--heads", "2", "--layers", "2",
         "--hidden", "9", "--seq", "5", "--batch", "2", "--steps", "1",
         "--grad-clip", ".05", "--dump-debug", out, "-t", "1")
    w = read(out, "init_weights")
    grad = read(out, "step0_grads")
    ids, targets = [read(out, "batch_" + k, "I") for k in ("x", "y")]
    v = len(set(corpus.read_bytes()))
    sizes = [v*8] + [8, 64, 64, 64, 64, 8, 72, 72, 72]*2 + [8, v*8]
    assert len(w) == len(grad) == sum(sizes)

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    def add(a, b):
        return [x+y for x, y in zip(a, b)]

    def rotate(z, t):
        for j in range(8):
            if j % 4 >= 2:
                continue
            angle = t / (100 if j % 4 else 1)
            c, s = math.cos(angle), math.sin(angle)
            x, y = z[j], z[j+2]
            z[j], z[j+2] = x*c-y*s, x*s+y*c
        return z

    def loss():
        pos = 0
        tensors = []
        for size in sizes:
            tensors.append(w[pos:pos+size])
            pos += size

        def mul(i, z):
            a = tensors[i]
            return [dot(a[j:j+len(z)], z) for j in range(0, len(a), len(z))]

        def norm(i, z):
            inv = 1/math.sqrt(dot(z, z)/8 + 1e-5)
            return [a*b*inv for a, b in zip(z, tensors[i])]

        total = 0
        for start in (0, 5):
            x = [w[i*8:i*8+8] for i in ids[start:start+5]]
            for off in (1, 10):
                h = [norm(off, z) for z in x]
                q, k = [[rotate(mul(i, z), t) for t, z in enumerate(h)]
                        for i in (off+1, off+2)]
                values = [mul(off+3, z) for z in h]
                for t in range(5):
                    att = []
                    for j in (0, 4):
                        p = [math.exp(dot(q[t][j:j+4], row[j:j+4])/2) for row in k[:t+1]]
                        att.extend(sum(a*b[l] for a, b in zip(p, values))/sum(p)
                                   for l in range(j, j+4))
                    mid = add(x[t], mul(off+4, att))
                    z = norm(off+5, mid)
                    act = [g*u/(1+math.exp(-g)) for g, u in zip(mul(off+6, z), mul(off+7, z))]
                    x[t] = add(mid, mul(off+8, act))
            for t, z in enumerate(x):
                logits = mul(20, norm(19, z))
                total += math.log(sum(map(math.exp, logits))) - logits[targets[start+t]]
        return total/10

    assert abs(loss()-read(out, "losses")[0]) < 1e-5
    final = read(out, "final_weights")
    scale = min(1, .05/(math.sqrt(dot(grad, grad))+1e-6))
    offset = 0
    worst = 0
    for i, size in enumerate(sizes):
        # Probe the largest gradient in each tensor, including both Q and K.
        indices = range(offset, offset+size)
        j = max(indices, key=lambda j: abs(grad[j]))
        old, h = w[j], 1e-5
        w[j] = old+h
        plus = loss()
        w[j] = old-h
        minus = loss()
        w[j] = old
        num = (plus-minus)/(2*h)
        assert abs(num-grad[j]) < 2e-7 + 1e-4*abs(num), (i, num, grad[j])
        worst = max(worst, abs(num-grad[j]))
        decay = 1 if size == 8 else 1-.001*.1
        for j in indices:
            g = grad[j]*scale
            want = w[j]*decay - .001*g/(abs(g)+1e-8)
            assert abs(want-final[j]) < 2e-7, (i, j, want, final[j])
        offset += size
    print(f"Python reference and clipped AdamW passed. Worst of 21 gradient probes {worst:.3g}")


def check(root, exe, asm=None):
    corpus = root / "text"
    corpus.write_bytes((b"ROMEO:\n" + bytes(range(32, 96)) + b"\n")*100)
    finite_differences(root, exe, corpus)
    common = ["--data", corpus, "--layers", "2", "--dim", "64", "--heads", "4",
              "--hidden", "128", "--seq", "16", "--batch", "2", "--steps", "10",
              "--warmup", "3", "--grad-clip", ".05", "--seed", "42", "--plain"]
    ckpt = root / "c.ckpt"
    single = root / "single"
    call(exe, *common, "-t", "1", "--dump-debug", single, "--save", ckpt)
    contents = ckpt.read_bytes()
    assert len(contents) == 576 + 90560*4
    assert struct.unpack_from("<4s7I2Q", contents) == (b"AGPT", 1, 65, 64, 2, 4, 128, 16, 10, 90560)
    assert contents[576:] == (single / "final_weights.bin").read_bytes()
    losses = read(single, "losses")
    assert losses[-1] < losses[0]
    for thread in ("4", "8"):
        out = root / thread
        call(exe, *common, "-t", thread, "--dump-debug", out)
        for f in single.iterdir():
            assert f.read_bytes() == (out / f.name).read_bytes(), (thread, f.name)
    sample = ["--sample-only", "--prompt", r"ROMEO:\n", "--sample-tokens", "32", "-t", "1"]
    for temp in ("0", ".8"):
        args = ["--load", ckpt, *sample, "--temp", temp, "--topp", ".9"]
        output = call(exe, *args)
        assert output.startswith(b"ROMEO:\n") and len(output) == 40
        assert output == call(exe, *args)
    resume = ["--load", ckpt, "--data", corpus, "--steps", "2", "--batch", "2",
              "-t", "2", "--eval-every", "1", "--eval-batches", "1",
              "--sample-every", "1", "--sample-tokens", "3"]
    plain = call(exe, *resume, "--plain")
    assert plain.count(b"val_loss=") == plain.count(b"--- sample @ step") == 3
    dashboard = call(exe, *resume, "--tui")
    assert b"\033[H" in dashboard and "Live sample at step 2" in dashboard.decode()
    broken = root / "bad"
    broken.write_bytes(contents[:-1])
    call(exe, "--load", broken, *sample, reject=True)
    call(exe, "--data", corpus, "--heads", "0", reject=True)
    call(exe, "--sample-only", reject=True)
    print(f"AGPT round trip and deterministic 1/4/8-thread runs passed. Loss {losses[0]:.6f} -> {losses[-1]:.6f}")
    if asm:
        other = root / "assembly"
        other.mkdir()
        ref = root / "asm.ckpt"
        call(asm, *common, "-t", "1", "--dump-debug", other, "--save", ref)
        assert contents[:576] == ref.read_bytes()[:576]
        for name in ("batch_x.bin", "batch_y.bin"):
            assert (other / name).read_bytes() == (single / name).read_bytes()
        for name, limit in (("init_weights", 1e-6), ("step0_grads", 1e-4),
                            ("losses", 1e-4), ("lrs", 1e-7), ("final_weights", 1e-4)):
            a, b = read(single, name), read(other, name)
            assert len(a) == len(b) and all(map(math.isfinite, a+b))
            delta = max(abs(x-y) for x, y in zip(a, b))
            print(f"C vs assembly {name} max absolute delta {delta:.4g}")
            assert delta < limit
        for checkpoint in (ref, ckpt):
            for temp in ("0", ".8"):
                args = ["--load", checkpoint, *sample, "--temp", temp, "--topp", ".9", "--seed", "1337"]
                assert call(exe, *args) == call(asm, *args)
        print("Cross-loading, greedy and seeded sampling passed in both directions")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp), *sys.argv[1:])
