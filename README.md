# llm.c

**This is an experiment. Do not use it in production.**

A tiny C11 port of the Qwen3-0.6B chat demo from [Alexey Fateev’s llm.asm](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e). The same decoder runs in a terminal or boots straight to a chat prompt on x86-64 UEFI. The smallest build here is **6,656 bytes**. The model is a separate **643,469,504-byte** file.

[llm.c](llm.c) reads the tokenizer and quantized weights, runs all 28 transformer layers, and streams the generated text. [efi.h](efi.h) adds firmware file and console I/O. The original builds use one core. The optional **multicore builds** use C SIMD intrinsics. There’s no C++, handwritten assembly, ML runtime, or inference service.

On an M3 Max with four workers, the fast C build generated **153.41 tokens/s** on a 64-token continuation. The faster of the two assembly builds reached **119.43 tokens/s**. Assembly led with one Mac worker and on both Linux x86-64 runners. For a separate 64-token prompt, eight C workers returned the first token in **96 ms**. See the [benchmarks](BENCHMARKS.md) for tests after the first token, Linux results and executable sizes.

## Try it in a terminal

Use a little-endian 64-bit Mac or Linux machine with Make and a recent Clang or GCC. If you already have a Qwen3-0.6B Q8_0 `.asmbin` v1 or v2, pass its path to `-m` and skip the model setup.

```sh
make
python3 -m venv build/venv
build/venv/bin/pip install numpy
make model PYTHON=build/venv/bin/python
./llm -m model.asmbin -p 'What is 2+2?' -n 8
# 2 + 2 = 4.
./llm -m model.asmbin --chat
```

The one-time [import](model.sh) uses curl, Python and NumPy. It downloads [Qwen’s Q8_0 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf) and [Fateev’s exporter](https://github.com/alesha-pro/llm.asm/blob/3aa1d9f97824f953baee71ab0382a45f6e2260a0/scripts/export_gguf_qwen3.py), checks their SHA-256 hashes and repacks the existing weights. Allow about 1.3 GB of temporary disk space. To reuse the pinned download, add `GGUF=/path/to/Qwen3-0.6B-Q8_0.gguf` to `make model`. Inference runs offline.

Chat remembers earlier turns until you enter `/clear` or the 2,048-token context fills. Use `/think`, `/nothink` and `/quit`. A reply defaults to 128 tokens. Use `--raw` for plain completion, `--print-tokens` to inspect token IDs and `--help` for other options. Sampling with `--temp` follows the original release’s approximate `--topp` cutoff. The default is greedy.

## Try multicore inference

After setting up the same model, use Apple Clang on macOS or GCC on Linux.

```sh
make llm-fast
./llm-fast -m model.asmbin -t 4 --chat
make check-fast
```

The CPU needs AArch64 DotProd (including Apple Silicon) or x86-64 AVX2, FMA and F16C. The Makefile selects instructions at build time. Use the original `make` target on older CPUs. `-t` accepts 1–64 worker partitions and defaults to the online CPU count capped at eight. Try `-t 1`, `-t 4` and `-t 8` on your machine. The fastest setting can differ between processing a long prompt and generating a reply.

[fast.h](fast.h) quantizes each input once and distributes complete matrix rows across [POSIX threads](workers.h). Each chat turn reuses the same workers through all layers and generated tokens. They wait briefly between jobs, then sleep if the wait persists. The program joins them before reading the next prompt. If fewer threads are available, each takes additional partitions.

Combining the three attention projections and the two feed-forward projections cuts seven matrix passes per layer to four. The [Arm](neon.h) and [x86](avx2.h) kernels accumulate four 32-element blocks in parallel.

[Prompt processing](prefill.h) reuses each weight row for up to 32 input tokens on Apple Silicon and eight elsewhere. Each token can only attend to its own position and earlier ones. Workers share attention work across key/value heads when there is enough to do. Generation still runs one token at a time.

## Boot without a host OS

```sh
make efi                                     # Clang and lld-link
make image                                   # also needs mtools and model.asmbin
make boot OVMF=/path/to/OVMF.fd              # also needs qemu-system-x86_64
```

`make boot` builds a 700 MiB FAT32 image and starts a 2 GiB VM with a serial console. Use a combined x64 OVMF firmware file. Software emulation can take several minutes for a short reply. For an existing FAT32 UEFI volume, the two files are `build/BOOTX64.EFI` at `/EFI/BOOT/BOOTX64.EFI` and `model.asmbin` at `/MODEL.BIN`.

For the **8 KiB multicore variant**, use `make efi-fast`, `make image-fast` or `make boot-fast OVMF=/path/to/OVMF.fd`. These write `build/fast/BOOTX64.EFI` and `build/fast.img` separately. The VM starts with four virtual CPUs.

[efi_fast.h](efi_fast.h) uses SSE2, which works with the baseline x64 register state. The boot processor makes a blocking [UEFI MP Services](https://github.com/tianocore/edk2/blob/master/MdePkg/Include/Protocol/MpService.h) call and waits while up to 64 other logical CPUs process rows. Four enabled CPUs give three workers. Firmware without MP Services or with fewer than three enabled CPUs uses one worker. A dispatch failure also switches to one worker. Firmware dispatch overhead can outweigh the parallel speedup.

Both freestanding builds use firmware for files, memory, ASCII keyboard input and text output. Neither needs libc or libm. Fateev’s Multiboot kernel supplies its own drivers and CPU management. The GPU, training and later OS projects are outside this experiment.

## Measurements and checks

These are complete executable sizes from Apple Clang 17 and LLD 19 for UEFI. The original and EFI builds use `-Oz`. The fast Mac build uses `-O3 -fno-unroll-loops`. File sizes vary by toolchain. The 448 MiB key/value cache lives in zero-initialized memory and takes no space in the model file or executable.

| Build | Execution environment | Bytes |
| --- | --- | ---: |
| `make efi` | x86-64 UEFI, freestanding | 6,656 |
| `make efi-fast` | x86-64 UEFI, SSE2 and MP Services | 8,192 |
| `make` | macOS arm64, system C library | 34,096 |
| `make llm-q8` | macOS arm64, 8-bit activations | 34,232 |
| `make llm-fast` | macOS arm64, batched prompts, DotProd and POSIX threads | 34,536 |

Run `make check` after `make model` to test real generation, raw completion, multi-turn recall, history reset and rejection of invalid inputs.

`make check-simd check-hosted` checks the SIMD kernels, worker handoffs and greedy tie breaking without model weights. `make check-fast` adds real-model tests, including a Python 3 comparison against a build that processes one prompt token at a time. It checks all first-step scores, generated token IDs, text, partial batches, a full context and two chat turns.

- The small build uses FP32 activations. For `What is 2+2?`, all eight greedy tokens matched the [NumPy reference](https://github.com/alesha-pro/llm.asm/blob/3aa1d9f97824f953baee71ab0382a45f6e2260a0/scripts/verify_ref.py). The maximum absolute difference across 151,936 first-step logits was 0.000051.
- The optional `llm-q8` build quantizes activations in blocks of 32. It matched eight out of eight tokens from the [ARM64 assembly engine](https://github.com/alesha-pro/llm.asm/tree/3aa1d9f97824f953baee71ab0382a45f6e2260a0/01-qwen3-inference/arm64) on both the arithmetic prompt and the raw prompt `The capital of France is`. The arithmetic prompt’s first-step logits matched byte for byte. Different rounding or activation modes can change later tokens.
- QEMU with OVMF booted the EFI build, loaded the same model, answered `2+2?` with `2 + 2 = 4.`, cleared history and exited chat. Physical hardware is untested.

The format and algorithms come from [llm.asm](https://github.com/alesha-pro/llm.asm). Its [MIT notice](LICENSE) is included. Model weights are distributed separately by [Qwen](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF).
