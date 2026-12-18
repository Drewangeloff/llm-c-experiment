# llm.c

**This is an experiment. Do not use it in production.**

A tiny C11 port of the Qwen3-0.6B chat demo from [Alexey Fateev’s llm.asm](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e). The same decoder runs in a terminal or boots straight to a chat prompt on x86-64 UEFI. The smallest build here is **6,656 bytes**. The model is a separate **643,469,504-byte** file.

[llm.c](llm.c) reads the tokenizer and quantized weights, runs all 28 transformer layers on one CPU core, and streams the generated text. [efi.h](efi.h) adds firmware file and console I/O. Both are C. There’s no C++, handwritten assembly, ML runtime, or inference service.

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

## Boot without a host OS

```sh
make efi                                     # Clang and lld-link
make image                                   # also needs mtools and model.asmbin
make boot OVMF=/path/to/OVMF.fd              # also needs qemu-system-x86_64
```

`make boot` builds a 700 MiB FAT32 image and starts a 2 GiB VM with a serial console. Use a combined x64 OVMF firmware file. Software emulation can take several minutes for a short reply. For an existing FAT32 UEFI volume, the two files are `build/BOOTX64.EFI` at `/EFI/BOOT/BOOTX64.EFI` and `model.asmbin` at `/MODEL.BIN`.

This is a freestanding UEFI application. It uses firmware services for file access, memory, ASCII keyboard input and text output. It has no libc or libm. The size tradeoff is that it relies on firmware instead of implementing the original Multiboot kernel, hardware drivers and multicore scheduler. The GPU, training and later OS projects are outside this experiment.

## Measurements and checks

These are complete executable sizes from Apple Clang 17 with `-Oz` and LLD 19 for UEFI. File sizes vary by toolchain. The 448 MiB key/value cache lives in zero-initialized memory and takes no space in the model file or executable.

| Build | Execution environment | Bytes |
| --- | --- | ---: |
| `make efi` | x86-64 UEFI, freestanding | 6,656 |
| `make` | macOS arm64, system C library | 34,096 |
| `make llm-q8` | macOS arm64, 8-bit activations | 34,232 |

Run `make check` after `make model` to test real generation, raw completion, multi-turn recall, history reset and rejection of invalid inputs.

- The small build uses FP32 activations. For `What is 2+2?`, all eight greedy tokens matched the [NumPy reference](https://github.com/alesha-pro/llm.asm/blob/3aa1d9f97824f953baee71ab0382a45f6e2260a0/scripts/verify_ref.py). The maximum absolute difference across 151,936 first-step logits was 0.000051.
- The optional `llm-q8` build quantizes activations in blocks of 32. It matched eight out of eight tokens from the [ARM64 assembly engine](https://github.com/alesha-pro/llm.asm/tree/3aa1d9f97824f953baee71ab0382a45f6e2260a0/01-qwen3-inference/arm64) on both the arithmetic prompt and the raw prompt `The capital of France is`. The arithmetic prompt’s first-step logits matched byte for byte. Different rounding or activation modes can change later tokens.
- QEMU with OVMF booted the EFI build, loaded the same model, answered `2+2?` with `2 + 2 = 4.`, cleared history and exited chat. Physical hardware is untested.

The format and algorithms come from [llm.asm](https://github.com/alesha-pro/llm.asm). Its [MIT notice](LICENSE) is included. Model weights are distributed separately by [Qwen](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF).
