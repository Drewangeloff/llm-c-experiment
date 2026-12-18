# How close did C get to llm.asm?

On an Apple M3 Max, the multicore C build reached **113.27 tokens/s** at eight worker partitions. Fateev’s Arm assembly reached **117.16 tokens/s** at the same setting. Four partitions were about as fast as eight for this short workload. All generated token IDs matched.

## Apple Silicon

These numbers compare [the Arm port at 3aa1d9f](https://github.com/alesha-pro/llm.asm/tree/3aa1d9f97824f953baee71ab0382a45f6e2260a0/01-qwen3-inference/arm64) with `llm-fast`. Both use signed Arm dot products, FP32 accumulation, Q8 activations, the same Qwen3-0.6B Q8_0 v2 model and synchronous libdispatch. The machine has 10 performance cores and four efficiency cores. A partition count is a request to libdispatch, which schedules the actual threads.

| Partitions | Assembly, tokens/s | C, tokens/s | C throughput relative to assembly | Assembly chat, ms | C chat, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 76.91 | 74.41 | 96.8% | 315.6 | 322.0 |
| 4 | 120.25 | 113.77 | 94.6% | 202.1 | 205.8 |
| 8 | 117.16 | 113.27 | 96.7% | 199.5 | 205.2 |

[The benchmark](tests/bench.py) discards a warm-up per setting and alternates program order. Times are medians of five fresh processes per setting, including startup, model mapping, prompt processing and output. Generation starts with token 9707 and requests 64 greedy tokens with ID printing enabled. The C CLI also emits decoded text in this mode. Chat times cover one `What is 2+2?` prompt with an eight-token limit and the exact reply `2 + 2 = 4.`. These are end-to-end rates. Longer prompts, different CPUs and background work can change the results.

### Improvement over the original C version

A separate run compared the original single-core `llm-q8` with `llm-fast -t 8` on those same inputs. It used one warm-up and three measured runs per program, alternating order. All 64 IDs and the arithmetic reply matched. The speedup includes compiler optimization, SIMD, shared projections and multicore execution.

| Workload | Original Q8 C | Optimized C | Speedup |
| --- | ---: | ---: | ---: |
| 64 tokens | 13.442 s | 0.563 s | 23.9× |
| Arithmetic chat | 4.476 s | 0.199 s | 22.5× |

### Size

| macOS arm64 executable | File bytes | Machine code bytes (Mach-O `__text`) |
| --- | ---: | ---: |
| Assembly with upstream link flags | 57,016 | 8,844 |
| Same assembly objects with the C build’s size flags | 35,272 | 8,844 |
| C with size flags | 34,376 | 11,956 |

Linker layout, page alignment and symbols account for much of the file size. The C executable is 896 bytes smaller after matching size flags, while its machine code section is 3,112 bytes larger. Both use macOS system libraries. The timing table uses the upstream executable. The model is a separate 643,469,504-byte file in every case.

### Reproduce on a Mac

From this checkout, first [prepare the model](README.md#try-it-in-a-terminal). The following commands use a new directory for the assembly source.

```sh
make llm-fast check-fast
git clone https://github.com/alesha-pro/llm.asm.git build/asm
git -C build/asm checkout --detach 3aa1d9f97824f953baee71ab0382a45f6e2260a0
arm=build/asm/01-qwen3-inference/arm64
out=build/macos/dotprod/threads/text
make -C "$arm" -f Makefile.macos TEXT=1 DOTPROD=1 THREADS=1 all "$out/test_logits"
python3 tests/bench.py "$arm/$out/asm-llm" --threads 1 4 8 --rounds 5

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

The scores matched byte for byte. I also compared text and generated token IDs for six greedy cases at eight partitions. Both the native Arm C build and the AVX2 C build under Rosetta matched the Arm assembly for all 76 requested tokens. This checks a small set of inputs. It does not guarantee identical output for every prompt.

| Prompt | Mode | Limit |
| --- | --- | ---: |
| `The capital of France is` | raw | 8 |
| `What is 2+2?` | chat | 8 |
| `Привет!` | chat | 12 |
| `def fibonacci(n):` | raw | 12 |
| `List three colors.` | chat | 12 |
| `Once upon a time` | raw | 24 |

## Linux x86-64

The [Ubuntu 24.04 run](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50365199025/job/155377365338) used an AMD EPYC 9V45 virtual machine. It built [Fateev’s original x86-64 release](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e) with `FAST_Q8=1` and C with GCC, OpenMP, AVX2, FMA and F16C. Both programs ran on the same runner, using the two inputs above and three timed repetitions after a warm-up. All 64 generated IDs matched at each setting.

| Workers | Assembly, tokens/s | C, tokens/s | C throughput relative to assembly | Assembly chat, ms | C chat, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 49.78 | 42.88 | 86.1% | 425.1 | 454.9 |
| 2 | 74.88 | 60.42 | 80.7% | 294.8 | 317.2 |
| 4 | 72.35 | 55.54 | 76.8% | 298.7 | 348.1 |

The C executable was **18,504 bytes**, 3,792 bytes larger than the 14,712-byte static assembly executable. The C file size excludes shared libraries, including the OpenMP runtime. Two workers were fastest for both engines on this VM. GitHub runners vary. An [earlier test](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50364096008/job/155373516045) used an Intel Xeon, so it cannot isolate the effect of adding AVX2 prefetching.

To repeat the comparison on Linux with GCC, NASM and binutils, start with the same model and a fresh checkout.

```sh
make CC=gcc llm-fast check-fast
git clone https://github.com/alesha-pro/llm.asm.git build/upstream
git -C build/upstream checkout --detach 48feccbfd57cb669440f31ff64958d95bb8b848e
make -C build/upstream inference FAST_Q8=1
python3 tests/bench.py build/upstream/build/asm-llm --threads 1 2 4 --rounds 3
```

## Bootable builds

The original **6,656-byte** UEFI executable and both original Mac executables rebuilt byte for byte against [the first release](https://github.com/Drewangeloff/llm-c-experiment/releases/tag/v0.1.0-experiment) with Apple Clang 17 and LLD 19. The original EFI SHA-256 is `4403d083056c508ffe2fcd322d773a2134269a5356c911171017bb1a3c597fd9`.

Enabling Q8 activations, SSE2 and firmware MP Services gives an **8,192-byte** UEFI application. [Fateev’s original Q8 kernel](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e/02-baremetal-os) is 24,252 bytes and includes its own hardware drivers and CPU startup. Both C builds delegate those tasks to firmware. The terminal benchmarks above cannot predict booted performance. Physical hardware remains untested.

[The firmware test](https://github.com/Drewangeloff/llm-c-experiment/actions/runs/50364096008/job/155373516045) booted a four-vCPU QEMU/OVMF guest. It saw three SSE2 workers, checked the answer to `2+2?`, exited with `/quit` and confirmed that the program never switched to the single-core fallback. On Ubuntu 24.04 with Clang, LLD, mtools, QEMU and OVMF installed, run `make image-fast && python3 tests/boot.py` after importing the model.
