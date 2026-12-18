# Boot Qwen3 from a disk or ISO

**Experiment only. Do not use in production.** The x86-64 UEFI program runs the same C decoder and tokenizer as the v3 terminal executable. It loads the weights from the boot volume into RAM and works offline. The model is separate from the executable.

## Try it in QEMU

On Ubuntu 24.04, install the tools below and [prepare the model](../README.md#try-it-in-a-terminal) once. Run these commands from the repository root.

```sh
sudo apt-get install make clang lld mtools qemu-system-x86 ovmf xorriso
make -C v3 os
make -C v3 os-run
```

The default VM has 2 GiB RAM, four virtual CPUs, a serial console and no network. Software CPU emulation can take minutes per reply. On a Linux host with KVM available, add `QEMU_FLAGS=-enable-kvm`. Add `DISPLAY_VM=1` to open the graphics console alongside serial. To use other OVMF builds set `OVMF` to a directory containing `OVMF_CODE_4M.fd` and `OVMF_VARS_4M.fd`. The VM writes to a separate copy of the variables file.

Try one token first. Quoting preserves the embedded spaces.

```sh
make -C v3 os-run CMDLINE='prompt="The capital of France is" raw=1 max_tokens=1 print_tokens=1 shutdown=1'
```

The pinned model should print “ Paris” with generated ID 12095. For a conversation that starts at boot and continues interactively, omit `shutdown=1` and `raw=1`.

## Build and test

| Target from the repository root | Result |
|---|---|
| `make -C v3 os` | `build/v3/BOOTX64.EFI` |
| `make -C v3 image` | 700 MiB FAT32 disk `build/v3/llm.img` |
| `make -C v3 os-iso` | UEFI El Torito optical image `build/v3/llm.iso` with the same FAT volume |
| `make -C v3 check-boot` | Boot a test disk and ISO on four virtual CPUs, check serial input, editing, commands, prompt and generated IDs, timings, context, worker count and shutdown |

For an existing x64 UEFI boot volume, copy the executable to `/EFI/BOOT/BOOTX64.EFI`, the model to `/MODEL.BIN` and optionally settings to `/LLM.CFG`. The app is unsigned. Use trusted weights. Use `MODEL=/absolute/path/to/model.asmbin` to package another compatible checkpoint. Use `FAST_Q8=0` to build with floating-point activations. Both activation modes read Q8_0 weights with v1 FP32 or v2 FP16 scales.

## Boot settings

The image targets write `CMDLINE` into `LLM.CFG`. Edit that UTF-8 file directly on a writable FAT volume. Separate assignments with spaces or newlines. Use single or double quotes around values containing spaces, with backslash escapes inside quoted values. The file limit is 8,192 bytes. Invalid options stop startup.

| Setting | Default | Meaning |
|---|---|---|
| `prompt` | None | Run this prompt first and retain the turn in chat history. |
| `max_tokens` | 128 | Generate at most 0–8,192 tokens per turn. |
| `ctx` | 2048 | Use 1–4,096 context positions, capped by the checkpoint. For 4,096 positions try `RAM=3072`. |
| `threads` | 0 | Use all available workers, or request a limit of 1–64. |
| `think` | 0 | Enable Qwen3 reasoning with 1. |
| `raw` | 0 | Omit the chat template with 1. |
| `single_turn` | 0 | Clear history between prompts with 1. |
| `temp` | 0 | Greedy generation at zero, sampling above zero. |
| `topp` | 0.95 | Relative probability cutoff for sampling, greater than zero and at most one. |
| `seed` | 42 | Unsigned 64-bit seed. Zero selects 1. |
| `print_tokens` | 0 | Print prompt and generated token IDs with 1. |
| `shutdown` | 0 | Power down after the initial batch prompt with 1. |

## Interactive controls

Press Enter to send a message. Backspace or Delete removes the last character. Use `/help` to list commands, `/think` and `/nothink` to change reasoning mode, or `/clear`, `/new` or `/reset` to forget history. The cache also resets when a new prompt would leave 64 or fewer spare positions. An oversized first prompt is clipped to the context length.

`/bench` clears the cache, runs the original CPU cache question for at most 64 generated tokens, then returns to an empty conversation. `/halt`, `/quit`, `exit` and Ctrl-D request firmware shutdown. Use a VM for testing since the command powers off the machine running the app.

The banner reports the TSC frequency, available processors, worker count, memory and model information. Times start at application entry and include reading the model. The clock uses the compiler’s timestamp-counter intrinsic calibrated against a 20 ms firmware stall. Each turn reports prompt processing and streamed generation separately. The first token comes from prompt processing. As in the original, decode throughput counts subsequent steps for multi-token replies. For a one-token reply the decode number mostly measures output time. Batch mode adds time to first token.

## Firmware and hardware scope

The [original assembly kernel](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e/02-baremetal-os) starts processors and owns the hardware drivers. The C program stays in x64 UEFI boot services. It uses firmware file access, memory allocation, keyboard input, text output, processor dispatch and shutdown. It ships without a host OS or C runtime. These images require UEFI. They do not implement a Multiboot 1 entry point, legacy BIOS boot, custom page tables, or direct VGA, PS/2, UART, APIC and ACPI drivers.

With separate text and Serial I/O protocols, output goes to both the screen and serial port. Serial receives UTF-8 bytes. The screen uses firmware UCS-2 with a placeholder for characters outside its range. On other firmware the app uses the configured system console, whose serial routing and available glyphs depend on the platform.

UEFI MP Services runs matrix rows and attention heads on up to 64 application processors while the boot processor waits. Four enabled CPUs give three possible workers. Without MP Services or with fewer than three enabled CPUs, inference runs on the boot processor. On dispatch failure it recomputes the work serially and continues on one core. Firmware dispatch overhead can outweigh the speedup. Physical hardware is untested.
