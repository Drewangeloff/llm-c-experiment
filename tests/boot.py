"""Exercise multicore UEFI chat over QEMU's serial console on Ubuntu 24.04."""
import os
import select
import shutil
import subprocess
import tempfile
import time


def chat(vm):
    deadline = time.monotonic() + 360
    log = bytearray()
    cursor = 0

    def expect(marker):
        nonlocal cursor
        while (at := log.find(marker, cursor)) < 0:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([vm.stdout], [], [], left)[0]:
                raise SystemExit(f"Timeout waiting for {marker!r}. Serial tail: {log[-2048:]!r}")
            chunk = os.read(vm.stdout.fileno(), 4096)
            if not chunk:
                raise SystemExit(f"QEMU exited before {marker!r}. Serial tail: {log[-2048:]!r}")
            log.extend(chunk)
            if b"falling back" in log:
                raise SystemExit(f"Multicore fallback. Serial tail: {log[-2048:]!r}")
        cursor = at + len(marker)

    expect(b"llm> ")
    if b"SSE2: 3 workers" not in log[:cursor]:
        raise SystemExit(f"Missing three-worker banner. Serial tail: {log[-2048:]!r}")
    vm.stdin.write(b"2+2?\r")
    expect(b"2 + 2 = 4.")
    expect(b"llm> ")
    vm.stdin.write(b"/quit\r")
    expect(b"Press Enter to exit.")
    print("PASS: SSE2, 3 workers, 2 + 2 = 4., /quit")


with tempfile.TemporaryDirectory() as tmp:
    nvram = shutil.copyfile("/usr/share/OVMF/OVMF_VARS_4M.fd", tmp + "/vars.fd")
    command = [
        "qemu-system-x86_64", "-machine", "q35", "-cpu", "max", "-smp", "4",
        "-m", "2048", "-nic", "none", "-display", "none", "-monitor", "none",
        "-serial", "stdio", "-no-reboot",
        "-drive", "if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd",
        "-drive", f"if=pflash,format=raw,file={nvram}",
        "-drive", "if=virtio,format=raw,readonly=on,file=build/fast.img",
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=0) as vm:
        try:
            chat(vm)
        finally:
            vm.kill()
