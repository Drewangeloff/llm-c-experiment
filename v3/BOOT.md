# Boot Qwen3 from a disk or ISO

**Experiment only. Do not use in production.** Two x86-64 boot options share the terminal program’s C decoder and tokenizer. The small UEFI application reads the weights from the boot volume. The [Multiboot kernel](#multiboot-1-and-hybrid-iso) takes the same file as a boot module, as in Fateev’s original OS. Both run offline without a host operating system.

## UEFI in QEMU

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

## UEFI build targets

| Target from the repository root | Result |
|---|---|
| `make -C v3 os` | `build/v3/BOOTX64.EFI` |
| `make -C v3 image` | 700 MiB FAT32 disk `build/v3/llm.img` |
| `make -C v3 os-iso` | UEFI El Torito optical image `build/v3/llm.iso` with the same FAT volume |
| `make -C v3 check-boot` | Boot a test disk and ISO on four virtual CPUs, check serial input, editing, commands, prompt and generated IDs, timings, context, worker count and shutdown |

For an existing x64 UEFI boot volume, copy the executable to `/EFI/BOOT/BOOTX64.EFI`, the model to `/MODEL.BIN` and optionally settings to `/LLM.CFG`. The app is unsigned. Use trusted weights. Use `MODEL=/absolute/path/to/model.asmbin` to package another compatible checkpoint. Use `FAST_Q8=0` to build with floating-point activations. Both activation modes read Q8_0 weights with v1 FP32 or v2 FP16 scales.

## Multiboot 1 and hybrid ISO

For the [original OS interface](https://github.com/alesha-pro/llm.asm/tree/48feccbfd57cb669440f31ff64958d95bb8b848e/02-baremetal-os), use a Linux x86-64 build host and a guest CPU with AVX2, FMA, F16C and XSAVE. Install the UEFI test tools above and the additional packages below. Use the exact revision of the external startup runtime shown here.

```sh
sudo apt-get install build-essential git grub-common grub-pc-bin grub-efi-amd64-bin
git clone https://github.com/kvm-unit-tests/kvm-unit-tests.git build/kvm
git -C build/kvm checkout --detach e1cac567e28134673e623652a6123dc3ebd23dde
make -C v3 multiboot
make -C v3 pc-run CMDLINE='raw=1 prompt="The capital of France is" max_tokens=1 threads=2 print_tokens=1 shutdown=1'
make -C v3 pc-iso
make -C v3 check-pc
```

`pc-run` uses QEMU’s Multiboot loader with `-kernel build/v3/llm.elf -initrd model.asmbin`. Omit `CMDLINE` for an interactive session. `pc-iso` creates `build/v3/multiboot.iso` with the kernel, model and GRUB. For a diskless VM, attach that ISO as the boot CD and connect a serial terminal to COM1 at 115200 8N1. Use a single-line `CMDLINE` when building the ISO. `check-pc` runs one batch prompt via direct loading, then boots the ISO with both SeaBIOS and OVMF and tests the interactive controls.

The kernel reads the Multiboot memory map, uses the model in place and puts the KV cache in free RAM. It counts enabled processors from ACPI with a firmware fallback, enables floating point and AVX on each processor and dispatches matrix rows and attention heads through the APIC. The C drivers handle COM1, VGA text, PS/2 keyboard input and VM power-off. Serial preserves UTF-8. VGA uses a one-cell approximation for unsupported characters. Use serial with UEFI GRUB, which may leave the display in graphics mode.

## Boot settings

The UEFI image targets write `CMDLINE` into `LLM.CFG`. Edit that UTF-8 file directly on a writable FAT volume. Separate assignments with spaces or newlines. Use single or double quotes around values containing spaces, with backslash escapes inside quoted values. The file limit is 8,192 bytes. Invalid options stop startup.

| Setting | Default | Meaning |
|---|---|---|
| `prompt` | None | Run this prompt first and retain the turn in chat history. |
| `max_tokens` | 128 | Generate at most 0–8,192 tokens per turn. |
| `ctx` | 2048 | Use up to the checkpoint limit. Zero requests the full context. For 4,096 positions try `RAM=3072`. |
| `threads` | 0 | Use all available workers, or request a limit of 1–64. |
| `think` | 0 | Enable Qwen3 reasoning with 1. |
| `raw` | 0 | Omit the chat template with 1. |
| `single_turn` | 0 | Clear history between prompts with 1. |
| `temp` | 0 | Greedy generation at zero, sampling above zero. |
| `topp` | 0.95 | Relative probability cutoff for sampling, from zero to one. |
| `seed` | 42 | Unsigned 64-bit seed. Zero selects 1. |
| `print_tokens` | 0 | Print prompt and generated token IDs with 1. |
| `shutdown` | 0 | Power down after the initial batch prompt with 1. |

## Interactive controls

For compatibility with the original verification scripts, the prompt is `asm-llm> ` and timing lines keep the `[asm-llm-os]` prefix. The startup banner identifies this C implementation.

Press Enter to send a message. Backspace or Delete removes the last character. Use `/help` to list commands, `/think` and `/nothink` to change reasoning mode, or `/clear`, `/new` or `/reset` to forget history. The cache also resets when a new prompt would leave 64 or fewer spare positions. An oversized first prompt is clipped to the context length.

`/bench` clears the cache, runs the original CPU cache question for at most 64 generated tokens, then returns to an empty conversation. `/halt`, `/quit`, `exit` and Ctrl-D request shutdown. Use a VM for testing since the command powers off the machine running the app.

The banner reports the TSC frequency, available processors, worker count, memory and model information. UEFI times include reading the model. Multiboot measures from entry into the C application after the bootloader has already loaded the module and started the runtime. Both read the CPU timestamp counter. UEFI calibrates against a 20 ms firmware stall and Multiboot uses the PC interval timer. Each turn reports prompt processing and streamed generation separately. The first token comes from prompt processing. As in the original, decode throughput counts subsequent steps for multi-token replies. For a one-token reply the decode number mostly measures output time. Batch mode adds time to first token.

## What the two builds depend on

* The small UEFI program uses boot services for memory, file access, input, display and MP Services. It runs without a C runtime. On a four-CPU guest, the firmware can dispatch three application processors while the boot processor coordinates them. If MP Services is unavailable, the program uses one core.
* The Multiboot build links the C application to the [pinned libcflat startup code](https://github.com/kvm-unit-tests/kvm-unit-tests/tree/e1cac567e28134673e623652a6123dc3ebd23dde). That dependency includes assembly for the initial 32-to-64-bit transition, page tables, interrupt entry and secondary CPU startup. The application uses C and platform headers. It does not use any llm.asm objects. The runtime identity-maps the first 4 GiB. Use a conventional PC VM with the model and working memory below that limit.
* The repository contains source for the C application. It does not distribute a linked kernel or a GRUB image. The external runtime has its own [GPLv2 licensing terms](https://github.com/kvm-unit-tests/kvm-unit-tests/blob/e1cac567e28134673e623652a6123dc3ebd23dde/COPYRIGHT).
* Boot tests run in QEMU with four virtual CPUs over serial. They do not establish compatibility with a particular physical system, Proxmox installation or keyboard layout.
