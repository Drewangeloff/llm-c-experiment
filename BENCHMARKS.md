# How close did C get to llm.asm?

On an M3 Max with eight worker partitions, batching cut the wait for the first token from **458 ms to 103 ms** on a 64-token prompt. The executable grew by **48 bytes**. Once generation started, the two C versions ran at nearly the same speed.

## What changed

The [first SIMD version](https://github.com/Drewangeloff/llm-c-experiment/blob/7fdeb6229e3954d3e5ad310cbd26dda658b9d41e/BENCHMARKS.md) read the weights for each prompt token in turn. The [batched version](prefill.h) applies each weight row to several known inputs before moving on. It stores successive keys and values of a head together and divides longer attention work across workers. Each position sees only its own prefix. Autoregressive generation still needs the preceding result to compute the next token.

The largest batch tested on Apple Silicon, 32, was fastest among 4, 8, 12, 16, 24 and 32 on the 64- and 128-token prompt tests. It adds about 2.2 MiB of zero-initialized working memory. Other hosted targets use a more conservative eight. Both EFI binaries keep their original processing path.

## Apple Silicon

The tests used Apple Clang 17 on a 14-core M3 Max with 10 performance cores. Both [upstream Arm builds](https://github.com/alesha-pro/llm.asm/tree/3aa1d9f97824f953baee71ab0382a45f6e2260a0/01-qwen3-inference/arm64) enabled text, DotProd and threading. The tiled assembly build also enabled `PREFILL=1` for four prompt positions at a time. All four programs used libdispatch, the same Qwen3-0.6B Q8_0 v2 model, greedy decoding and identical worker settings. Libdispatch chooses the actual thread count.

### Lower times are better for prompts and chat

| Workload | Workers | Previous C | Batched C | Assembly | Tiled assembly |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 inputs, first output | 1 | 650.9 ms | 489.9 ms | 637.3 ms | 540.1 ms |
| 64 inputs, first output | 4 | 448.4 ms | 156.8 ms | 426.8 ms | 531.9 ms |
| 64 inputs, first output | 8 | 457.6 ms | **102.8 ms** | 433.0 ms | 533.4 ms |
| Arithmetic chat | 1 | 318.3 ms | 260.7 ms | 308.6 ms | 287.7 ms |
| Arithmetic chat | 4 | 198.7 ms | 120.8 ms | 194.5 ms | 244.9 ms |
| Arithmetic chat | 8 | 196.4 ms | **102.3 ms** | 191.4 ms | 241.9 ms |

### Higher rates are better for generation

| Workers | Previous C, tokens/s | Batched C, tokens/s | Assembly, tokens/s | Tiled assembly, tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 75.72 | 74.62 | 77.31 | 77.56 |
| 4 | 116.13 | 116.72 | 121.21 | 120.60 |
| 8 | 115.13 | 116.05 | 121.01 | 120.70 |

[The benchmark](tests/bench.py) rotates program order and discards one warm-up per setting. Each Mac result is the median of five new processes, including startup, model mapping and output. The prompt case passes 64 synthetic IDs from 9707 in steps of 37 and requests one token. Generation starts with ID 9707 and requests 64 tokens. Both cases check every generated ID across all runs and executables. The C CLI also writes decoded text in token mode. Chat checks the exact reply to `What is 2+2?` with an eight-token limit. Timing includes prompt processing in all three cases.

### Executable size

| macOS arm64 executable | File bytes | Machine code bytes (Mach-O `__text`) |
| --- | ---: | ---: |
| Assembly with upstream link flags | 57,016 | 8,844 |
| Same assembly objects with the C build’s size flags | 35,272 | 8,844 |
| Previous C | 34,376 | 11,956 |
| Batched C | 34,424 | 13,892 |

Linker layout, page alignment and symbols account for much of the file size. Batched C is 848 bytes smaller than the matched assembly executable, while its machine code section is 5,048 bytes larger. The timing tables use the upstream link flags for assembly. The model is a separate 643,469,504-byte file.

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
git worktree add --detach build/previous 7fdeb6229e3954d3e5ad310cbd26dda658b9d41e
make -C build/previous llm-fast
python3 tests/bench.py "$arm/$out/asm-llm" --threads 1 4 8 --rounds 5 \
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

The scores matched byte for byte. The [batch tests](tests/prefill.py) also compare first-step logits, generated IDs and text with a one-token build at 13 prompt lengths from 1 to 65, including the batch boundaries and an exactly full context. They check a second chat turn without clearing history. The new Mac build also matched the previous executable on 257- and 512-token inputs with eight generated tokens, including all 151,936 first-step scores. Both the native Arm C build and the AVX2 C build under Rosetta matched the Arm assembly for all 76 requested tokens. This checks a small set of inputs. It does not guarantee identical output for every prompt.

| Prompt | Mode | Limit |
| --- | --- | ---: |
| `The capital of France is` | raw | 8 |
| `What is 2+2?` | chat | 8 |
| `Привет!` | chat | 12 |
| `def fibonacci(n):` | raw | 12 |
| `List three colors.` | chat | 12 |
| `Once upon a time` | raw | 24 |

## Linux x86-64

[The Ubuntu 24.04 benchmark](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50368880954/job/155390186301) ran all three programs on one four-vCPU AMD EPYC 9V74 runner. It used GCC with AVX2, FMA, F16C and OpenMP for C, and [Fateev’s original x86-64 release](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e) with `FAST_Q8=1`. The inputs were the same as the Mac tests. Each entry is a median of three timed runs after warm-up.

| Workload | Workers | Previous C | Batched C | Assembly |
| --- | ---: | ---: | ---: | ---: |
| 64 inputs, first output | 1 | 1,345.5 ms | 1,027.0 ms | 1,205.3 ms |
| 64 inputs, first output | 2 | 1,091.6 ms | **561.9 ms** | 898.3 ms |
| 64 inputs, first output | 4 | 1,219.9 ms | 568.5 ms | 888.2 ms |
| Arithmetic chat | 1 | 560.6 ms | 486.2 ms | 539.3 ms |
| Arithmetic chat | 2 | 446.5 ms | **308.2 ms** | 398.0 ms |
| Arithmetic chat | 4 | 458.4 ms | 319.7 ms | 382.2 ms |
| Generation | 1 | 35.75 tokens/s | 35.35 tokens/s | 40.03 tokens/s |
| Generation | 2 | 45.85 tokens/s | **45.89 tokens/s** | 54.74 tokens/s |
| Generation | 4 | 41.27 tokens/s | 42.89 tokens/s | 53.07 tokens/s |

The Linux C executable shrank from 18,504 to **18,360 bytes**. The 14,712-byte assembly executable is static. The C file size excludes shared libraries, including the OpenMP runtime. On this runner, batching reduced the median time to first output by 49% at two workers. Generation throughput stayed close to the previous C version, at 83.8% of assembly. The results combine batching, attention layout, x86 prefetch and linker changes. Compare programs within one run because GitHub assigns different hardware across runs.

To repeat on Linux with GCC, NASM and binutils, start with the same model and a fresh checkout.

```sh
make CC=gcc llm-fast check-fast
git worktree add --detach build/previous 7fdeb6229e3954d3e5ad310cbd26dda658b9d41e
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

[The firmware test](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50368880954/job/155390186301) booted a four-vCPU QEMU/OVMF guest. It saw three SSE2 workers, checked the answer to `2+2?`, exited with `/quit` and confirmed that the program never switched to the single-core fallback. On Ubuntu 24.04 with Clang, LLD, mtools, QEMU and OVMF installed, run `make image-fast && python3 tests/boot.py` after importing the model.
