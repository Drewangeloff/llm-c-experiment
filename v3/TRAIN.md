# Train and sample Mini-GPT in C

This is an experiment. Do not use it in production.

The trainer builds a small character model from scratch on your CPU. It works
independently of the Qwen checkpoint. It needs a C11 compiler, POSIX threads,
libm and a little-endian 64-bit host. Run the following commands from the
repository root on macOS or Linux.

## A short run

Use your own plain text file or download the same
[Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
used by the original project.

```sh
make -C v3 train
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt \
  -o build/v3/shakespeare.txt
build/v3/train --data build/v3/shakespeare.txt --layers 2 --dim 64 --heads 4 \
  --hidden 128 --batch 2 --seq 16 --steps 100 --warmup 10 -t 4 \
  --eval-every 25 --eval-batches 2 --sample-every 50 --sample-tokens 60 \
  --prompt 'ROMEO:\n' --save build/v3/demo.gptckpt
build/v3/train --load build/v3/demo.gptckpt --sample-only --prompt 'JULIET:\n' \
  --sample-tokens 100 --temp .75 --topp .92 --seed 1337 -t 4
```

This short run demonstrates the loop. Expect rough samples. For Fateev's
larger training configuration use `--layers 6 --dim 192 --heads 6 --hidden 512
--batch 16 --seq 256 --steps 1500 --lr .002 --wd .15 --warmup 100`.
The C kernel divides matrix work and attention heads among a persistent
pthread team. Each output has a fixed summation order across worker counts.
The default build optimizes for executable size. For a separate speed build,
run `make -C v3 train BUILD=../build/v3-speed CFLAGS=-O3`.

## Behavior

- The trainer assigns token IDs to sorted bytes and splits the corpus 90/10.
  Each enabled split needs at least `--seq` plus one byte. Validation uses the
  same batches at every evaluation. Use `--eval-every 0` or `--sample-every 0`
  to turn off periodic evaluation or generation.
- The model uses FP32 weights, separate embedding and output matrices, pre-norm
  RMSNorm, split-half rotary positions, causal attention and SwiGLU. Training
  computes all parameter gradients, clips the global gradient norm and uses
  AdamW with decay on matrices only. Linear warmup leads into cosine decay.
- `--tui` shows the Braille loss plot, validation points, metrics and live sample.
  `--plain` prints logs. The default depends on whether stdout is a terminal.
  Run `build/v3/train --help` for all flags. Head width must be even. The C
  implementation allows up to 64 layers, 4,096 positions and 64 workers.
- `--temp 0` chooses the highest logit. For positive temperatures the sampler
  follows upstream's approximate probability cutoff, keeping probabilities at
  least `max_probability * (1 - topp)` before sampling in token-ID order.
  Prompts support literal `\n` escapes and generation uses a sliding window.
- The original [AGPT v1 checkpoint](https://github.com/alesha-pro/llm.asm/blob/48feccbfd57cb669440f31ff64958d95bb8b848e/03-minigpt-train/train_constants.inc)
  stores a 64-byte header, two 256-byte vocabulary tables and the flat FP32
  parameters. With both `--load` and `--data`, training starts from those
  weights with fresh AdamW moments, learning-rate schedule and RNG. Use
  a head width (dimension divided by heads) and hidden width divisible by
  16 for the original assembly program.
  Its checkpoint format has no space for optimizer state.

## Verify the math

```sh
make -C v3 check-train
# Optional on Linux x86-64 after building the pinned original with make train
make -C v3 check-train ASM_TRAIN=/absolute/path/to/build/asm-gpt-train
```

The Python standard-library test compares a small model against an independent
double-precision forward pass, probes a derivative in each of the 21 tensors
of a two-layer model, and checks the first clipped AdamW update. It also checks
the checkpoint layout, validation, sampling, malformed input and byte-for-byte
reproducibility at 1, 4 and 8 workers. With the original trainer it compares
initialization, batches, all gradient and weight values, losses, rates and
greedy and seeded generations from both checkpoints.

For a separate PyTorch comparison, run the original
[verification harness](https://github.com/alesha-pro/llm.asm/blob/48feccbfd57cb669440f31ff64958d95bb8b848e/scripts/verify_train_ref.py)
with `--bin build/v3/train --data build/v3/shakespeare.txt`. The
`--dump-debug DIR` mode fixes one batch across every step and writes the
eight upstream binary artifacts, including the first gradient before clipping.
