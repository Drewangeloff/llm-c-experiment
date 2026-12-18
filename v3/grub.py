"""Keep the quoted prompt intact when GRUB constructs a Multiboot command line."""
import os

args = os.getenv("CMDLINE", "")
if any(c in args for c in "\r\n"):
    raise SystemExit("Use a single-line CMDLINE for GRUB")
args = args.replace("'", "'\\''")
print("set timeout=0\nset default=0\nmenuentry 'llm.c' {")
print("    set gfxpayload=text")
print(f"    multiboot /boot/llm.elf '{args}'")
print("    module /boot/model.bin\n    boot\n}")
