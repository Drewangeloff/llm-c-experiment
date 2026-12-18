# How close did C get to llm.asm?

The multicore C build beat both Arm assembly builds on token generation with four and eight workers on an M3 Max. With four workers, the 64-token test rose from **113.69 to 153.41 tokens/s**. The faster assembly build reached **119.43 tokens/s**. That's a 28.5% lead over assembly and a 34.9% improvement over the previous C build. Assembly retained a small lead with one worker.

## What changed

The [previous C version](https://github.com/Drewangeloff/llm-c-experiment/blob/e557f8abc211ecf0e36502ec03f7648065e923cf/BENCHMARKS.md) reused weights across prompt positions but dispatched each matrix operation separately. Generating one token takes four matrix passes in each of 28 layers and one final vocabulary projection. Those 113 calls make the cost of handing work to threads significant.

The [new version](workers.h) starts one set of POSIX threads per turn. Each worker owns complete rows, signals completion through a separate atomic flag, and waits for the next job. Waiting workers spin briefly, which costs CPU time, then sleep during longer stalls. The program joins them before returning to the chat prompt. It also splits attention work earlier, unrolls short reductions in Clang, and scans 16 independent groups of scores before finding the first token with the highest score. Greedy ties still go to the lowest ID.

The [prompt path](prefill.h) still batches up to 32 known positions on Apple Silicon and eight elsewhere. Generation runs the entire model for each new token. All builds use the same weights. Both UEFI binaries keep their original processing path.

## Apple Silicon

These measurements used Apple Clang 17 on a 14-core M3 Max with 10 performance cores. Both [upstream Arm builds](https://github.com/alesha-pro/llm.asm/tree/3aa1d9f97824f953baee71ab0382a45f6e2260a0/01-qwen3-inference/arm64) enabled text, DotProd and threading. Tiled assembly also enabled `PREFILL=1` for four prompt positions at a time. All four programs used the same Qwen3-0.6B Q8_0 v2 model, greedy decoding and worker settings. Assembly and previous C used libdispatch, which chooses how many threads to run. The new C build counts the calling thread as one worker.

### Generation from one input ID

| Workers | Previous C, tokens/s | New C, tokens/s | Assembly, tokens/s | Tiled assembly, tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 72.55 | 74.05 | **74.80** | 74.67 |
| 4 | 113.69 | **153.41** | 119.43 | 118.34 |
| 8 | 114.11 | **141.16** | 118.85 | 118.91 |

[The benchmark](tests/bench.py) starts from ID 9707 and requests 64 tokens. It rotates program order, discards a warm-up and takes the median of five runs. Each run includes process startup, model mapping, the first input and output. The C CLI also writes decoded text in token mode. The generated IDs matched across every program, thread setting and repetition. This continuation is repetitive, so we checked two longer prompts separately.

### Generation after the first output

| Prompt | Workers | Previous C, tokens/s | New C, tokens/s | Assembly, tokens/s | Tiled assembly, tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 1 | 76.82 | 79.36 | **80.58** | 80.17 |
| Code | 4 | 111.82 | **145.97** | 118.79 | 118.89 |
| Code | 8 | 96.00 | **111.49** | 102.61 | 104.65 |
| Story | 1 | 75.27 | 79.07 | 79.44 | **79.53** |
| Story | 4 | 95.94 | **123.55** | 98.63 | 103.46 |
| Story | 8 | 92.65 | **108.49** | 94.67 | 100.43 |

With four workers, C was **22.8% faster on code** and **19.4% faster on the story** than the faster assembly build. These were separate runs from the short test above. Clock speeds and system load can change between runs, so compare programs within a row.

The code prompt was the raw prefix `def fibonacci(n):`. The chat prompt was `Write a short story about a lighthouse keeper.` Each program received the same pre-tokenized IDs. The benchmark paired a one-output run with a 129-output run and alternated their order. The reported rate is 128 divided by the median of five elapsed-time differences after a warm-up pair. Subtraction estimates the time spent generating the additional tokens. It removes most startup and prompt costs, but includes timing noise from two separate processes. The benchmark checks the first token and all 129 output IDs in each pair against a shared reference.

### Time to first output and short chat

| Workload | Workers | Previous C | New C | Assembly | Tiled assembly |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 inputs, first output | 1 | 497.3 ms | **481.6 ms** | 655.8 ms | 547.3 ms |
| 64 inputs, first output | 4 | 160.6 ms | **146.3 ms** | 437.2 ms | 541.9 ms |
| 64 inputs, first output | 8 | 105.4 ms | **95.8 ms** | 443.1 ms | 542.6 ms |
| Arithmetic chat | 1 | 267.0 ms | **265.1 ms** | 320.4 ms | 288.3 ms |
| Arithmetic chat | 4 | 128.2 ms | **105.3 ms** | 199.3 ms | 246.5 ms |
| Arithmetic chat | 8 | 106.5 ms | **87.2 ms** | 195.7 ms | 243.8 ms |

These are end-to-end medians over five runs after a warm-up. The prompt case passes 64 synthetic IDs from 9707 in steps of 37 and checks the first output ID. Chat checks the exact reply to `What is 2+2?` with an eight-token limit. Four workers were fastest for generation among the settings tested. Eight workers returned the first token fastest on the longer input.

### Executable size

| macOS arm64 executable | File bytes | Machine code bytes (Mach-O `__text`) |
| --- | ---: | ---: |
| Assembly with upstream link flags | 57,016 | 8,844 |
| Same assembly objects with the C build’s size flags | 35,272 | 8,844 |
| Previous C | 34,424 | 13,892 |
| New C | 34,536 | 12,428 |

The C executable grew by 112 bytes. Its machine code shrank by 1,464 bytes after tuning loop unrolling and compiling the CLI for size. The file is 736 bytes smaller than assembly with matched link flags, while its machine code is 3,584 bytes larger. Linker layout, page alignment and symbols affect file size. Timings use the original assembly link flags. The 643,469,504-byte model is separate.

### Reproduce on a Mac

From this checkout, first [prepare the model](README.md#try-it-in-a-terminal). The following commands use a new directory for the assembly source.

```sh
make llm-fast check-fast
git clone https://github.com/alesha-pro/llm.asm.git build/asm
git -C build/asm checkout --detach 3aa1d9f97824f953baee71ab0382a45f6e2260a0
arm=build/asm/01-qwen3-inference/arm64
out=build/macos/dotprod/threads/text
make -C "$arm" -f Makefile.macos TEXT=1 DOTPROD=1 THREADS=1 all "$out/test_logits"
make -C "$arm" -f Makefile.macos TEXT=1 DOTPROD=1 THREADS=1 PREFILL=1 all
git worktree add --detach build/previous e557f8abc211ecf0e36502ec03f7648065e923cf
make -C build/previous llm-fast
python3 tests/bench.py "$arm/$out/asm-llm" --threads 1 4 8 --rounds 5 \
    --previous build/previous/llm-fast \
    --prefill-asm "$arm/build/macos/dotprod/threads/prefill/text/asm-llm"

# Estimate generation speed after the first token on code and prose.
python3 tests/bench.py "$arm/$out/asm-llm" --threads 1 4 8 --rounds 5 --decode --tokens 128 \
    --previous build/previous/llm-fast \
    --prefill-asm "$arm/build/macos/dotprod/threads/prefill/text/asm-llm"

# Reuse the same object files and change the linker options only.
(cd "$arm/$out" && clang -arch arm64 -nostdlib -Wl,-e,_main,-dead_strip,-x,-no_data_const \
    -o asm-small main.o syscalls.o transformer.o attention.o math.o matmul.o text.o darwin_workers.o -lSystem)
wc -c llm-fast "$arm/$out/asm-llm" "$arm/$out/asm-small"
size -m llm-fast "$arm/$out/asm-small"

# Compare every one of the 151,936 first-step scores.
tmp=$(mktemp -d)
"$arm/$out/test_logits" -m model.asmbin -t 8 -p 'What is 2+2?' -n 1 > "$tmp/asm.f32"
./llm-fast -m model.asmbin -t 8 -p 'What is 2+2?' -n 1 --dump-logits "$tmp/c.f32"
cmp "$tmp/asm.f32" "$tmp/c.f32"
```

The scores matched byte for byte. The [batch tests](tests/prefill.py) compare first-step logits, generated IDs and text with a one-token build at 13 prompt lengths from 1 to 65, including the batch boundaries and an exactly full context. They check a second chat turn without clearing history. The new Mac build also matched the previous executable on 257- and 512-token inputs with eight generated tokens, including all 151,936 first-step scores. Two seeded sampling runs matched previous C at four and eight workers.

[Worker tests](tests/hosted.c) check that each partition runs once, even with fewer threads than partitions. They also check greedy tie breaking. ThreadSanitizer passed these tests and an eight-token arithmetic reply with three workers on the Mac. AddressSanitizer and UndefinedBehaviorSanitizer passed the batch tests.

Both the native Arm C build and the AVX2 C build under Rosetta matched the Arm assembly for all 76 requested tokens below. These examples cannot guarantee identical output for every prompt.

| Prompt | Mode | Limit |
| --- | --- | ---: |
| `The capital of France is` | raw | 8 |
| `What is 2+2?` | chat | 8 |
| `Привет!` | chat | 12 |
| `def fibonacci(n):` | raw | 12 |
| `List three colors.` | chat | 12 |
| `Once upon a time` | raw | 24 |

## Linux x86-64

The [Ubuntu 24.04 run](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50374568225/job/155409982457) used one four-vCPU Intel Xeon 6975P-C runner. Both C executables used GCC, AVX2, FMA and F16C. Previous C used OpenMP. New C used POSIX threads. The assembly baseline was [Fateev’s original x86-64 release](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e) with `FAST_Q8=1`. These are end-to-end medians over three runs after warm-up with the same inputs as the short Mac tests.

| Workload | Workers | Previous C | New C | Assembly |
| --- | ---: | ---: | ---: | ---: |
| 64 inputs, first output | 1 | 1,014.1 ms | **978.5 ms** | 1,915.5 ms |
| 64 inputs, first output | 2 | 560.0 ms | **547.5 ms** | 1,007.0 ms |
| 64 inputs, first output | 4 | **530.8 ms** | 536.1 ms | 811.7 ms |
| Arithmetic chat | 1 | 576.7 ms | **568.0 ms** | 854.7 ms |
| Arithmetic chat | 2 | 332.9 ms | **313.1 ms** | 454.0 ms |
| Arithmetic chat | 4 | 301.1 ms | **285.6 ms** | 362.8 ms |
| Generation | 1 | 23.62 tokens/s | 24.23 tokens/s | **24.71 tokens/s** |
| Generation | 2 | 40.95 tokens/s | 45.76 tokens/s | **47.90 tokens/s** |
| Generation | 4 | 48.01 tokens/s | 55.01 tokens/s | **60.80 tokens/s** |

With four workers the C build gained 14.6% over previous C and reached 90.5% of assembly throughput. Assembly won generation at all three settings on this runner. Both C files measured 18,360 bytes, excluding shared libraries. The static assembly executable measured 14,712 bytes. GitHub assigns different CPUs across runs, so compare programs on the same runner.

A [second run on a Xeon Platinum 8573C](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50374581095/job/155410029308) gave a similar result with four workers. C improved from 36.84 to 40.73 tokens/s, or 90.1% of assembly's 45.21 tokens/s. Both runners passed the generation, sanitizer and firmware checks.

To repeat on Linux with GCC, NASM and binutils, start with the same model and a fresh checkout.

```sh
make CC=gcc llm-fast check-fast
git worktree add --detach build/previous e557f8abc211ecf0e36502ec03f7648065e923cf
make -C build/previous CC=gcc llm-fast
git clone https://github.com/alesha-pro/llm.asm.git build/upstream
git -C build/upstream checkout --detach 48feccbfd57cb669440f31ff64958d95bb8b848e
make -C build/upstream inference FAST_Q8=1
python3 tests/bench.py build/upstream/build/asm-llm \
    --previous build/previous/llm-fast --threads 1 2 4 --rounds 3
```

## Bootable builds

The original **6,656-byte** UEFI executable and both original Mac executables rebuilt byte for byte against [the first release](https://github.com/Drewangeloff/llm-c-experiment/releases/tag/v0.1.0-experiment) with Apple Clang 17 and LLD 19. The original EFI SHA-256 is `4403d083056c508ffe2fcd322d773a2134269a5356c911171017bb1a3c597fd9`.

Enabling Q8 activations, SSE2 and firmware MP Services gives an **8,192-byte** UEFI application. [Fateev’s original Q8 kernel](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e/02-baremetal-os) is 24,252 bytes and includes its own hardware drivers and CPU startup. Both C builds delegate those tasks to firmware. The terminal benchmarks above cannot predict booted performance. Physical hardware remains untested.

[The firmware test](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50374568225/job/155409982457) booted a four-vCPU QEMU/OVMF guest. It saw three SSE2 workers, checked the answer to `2+2?`, exited with `/quit` and confirmed that the program never switched to the single-core fallback. On Ubuntu 24.04 with Clang, LLD, mtools, QEMU and OVMF installed, run `make image-fast && python3 tests/boot.py` after importing the model.
