"""Boot a four-CPU chat VM through OVMF, GRUB or QEMU's Multiboot loader."""
import pathlib
import select
import shutil
import subprocess
import sys
import tempfile
import time
import os
import runpy


def verify(vm, batch):
    log = bytearray()
    deadline = time.monotonic() + 360
    cursor = 0

    def expect(marker):
        nonlocal cursor
        while (at := log.find(marker, cursor)) < 0:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([vm.stdout], [], [], left)[0]:
                raise SystemExit(f"Timeout waiting for {marker!r}: {log[-2048:]!r}")
            block = os.read(vm.stdout.fileno(), 4096)
            if not block:
                raise SystemExit(f"QEMU exited before {marker!r}: {log[-2048:]!r}")
            log.extend(block)
            if any(s in log for s in (b"falling back", b"Invalid ", b"Cannot read",
                                     b"Requires AVX2", b"Unhandled exception", b"ASSERTION FAIL")):
                raise SystemExit(f"Boot failure: {log[-2048:]!r}")
        cursor = at + len(marker)

    expect(b"Loading MODEL.BIN")
    expect(b"4/4 x86-64 cores online")
    if batch:
        for marker in (b"workers=2", b"Prompt: The capital of France is",
                       b"PROMPT_TOKENS:785,6722,315,9625,374", b" Paris",
                       b"GEN_TOKENS:12095", b"prefill: 5 tok", b"decode : 1 tok",
                       b"cores=2) ctx=6/128", b"boot->1st-tok"):
            expect(marker)
    else:
        expect(b"workers=4" if mode else b"workers=3")
        for command, reply in [(b"/help", b"Chat commands:"), (b"/think", b"think=1"),
                               (b"/nothink", b"think=0"), (b"/cleax\br", b"ctx=0/2048"),
                               (b"/new", b"history cleared"), (b"/reset", b"history cleared")]:
            expect(b"asm-llm> ")
            vm.stdin.write(command + b"\r")
            expect(reply)
        expect(b"asm-llm> ")
        vm.stdin.write(b"/quit\r")
    expect(b"Powering off bare-metal VM...")
    if vm.wait(timeout=15):
        raise SystemExit(f"Shutdown failed: {log[-1024:]!r}")
    if batch and os.getenv("VERIFY_OS"):
        parse = runpy.run_path(os.environ["VERIFY_OS"])["parse_os_output"]
        result = parse(bytes(log))
        expected = dict(prompt_tokens="785,6722,315,9625,374", gen_tokens="12095",
                        text=" Paris", cores=2, smp_online=4, prefill_tok=5, decode_tok=1,
                        ctx_used=6, ctx_max=128)
        for key, value in expected.items():
            if result[key] != value:
                raise SystemExit(f"Upstream OS parser: {key} expected {value!r}, got {result[key]!r}")
        print("PASS: upstream verify_os.py parsed all output and timing markers")
    print(log[log.index(b"Loading MODEL.BIN"):].decode(errors="replace"))
    print("PASS:", mode or "UEFI", "batch" if batch else "serial editing, commands and shutdown")


image, firmware = map(pathlib.Path, sys.argv[1:3])
mode = sys.argv[3] if len(sys.argv)>3 else ""
iso = image.suffix == ".iso"
with tempfile.TemporaryDirectory() as tmp:
    command = [
        "qemu-system-x86_64", "-machine", "pc" if mode else "q35", "-cpu", "max", "-smp", "4",
        "-m", "2048", "-nic", "none", "-display", "none", "-monitor", "none",
        "-serial", "stdio", "-no-reboot",
    ]
    if mode in ("", "efi"):
        nvram = shutil.copyfile(firmware / "OVMF_VARS_4M.fd", tmp + "/vars.fd")
        command += ["-drive", f"if=pflash,format=raw,readonly=on,file={firmware}/OVMF_CODE_4M.fd",
                    "-drive", f"if=pflash,format=raw,file={nvram}"]
    if mode == "direct":
        command += ["-kernel", str(image), "-initrd", str(firmware), "-append",
                    'raw=1 prompt="The capital of France is" max_tokens=1 threads=2 ctx=128 print_tokens=1 shutdown=1']
    elif iso:
        command += ["-cdrom", str(image)]
    else:
        command += ["-drive", f"if=virtio,format=raw,readonly=on,file={image}"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=0) as vm:
        try:
            verify(vm, mode == "direct" or (not mode and iso))
        finally:
            vm.kill()
