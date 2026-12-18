# Run with make -C v3. Keep every artifact separate from the first two builds.
BUILD ?= ../build/v3
MODEL ?= ../model.asmbin
CLANG ?= clang
LLD ?= lld-link
QEMU ?= qemu-system-x86_64
OVMF ?= /usr/share/OVMF
SMP ?= 4
RAM ?= 2048
FAST_Q8 ?= 1
export CMDLINE
export VERIFY_OS

.PHONY: os image os-iso os-run check-boot
os: $(BUILD)/BOOTX64.EFI
$(BUILD)/BOOTX64.EFI: llm.c encode.h qmath.h boot.h boot_chat.h boot.mk $(BUILD)/.mode-$(FAST_Q8)
	mkdir -p $(BUILD)
	$(CLANG) --target=x86_64-pc-windows-msvc -std=c11 -Oz -Wall -Wextra -DEFI \
	    -DFAST_Q8=$(FAST_Q8) -ffp-contract=off -fno-math-errno -ffreestanding \
	    -fno-builtin -mno-red-zone -mno-stack-arg-probe -c llm.c -o $(BUILD)/boot.obj
	$(LLD) /nodefaultlib /subsystem:efi_application /entry:efi_main /opt:ref \
	    /merge:.rdata=.text /timestamp:0 /out:$@ $(BUILD)/boot.obj
	wc -c $@

image: os
	test -s "$(MODEL)"
	mformat -i $(BUILD)/llm.img -F -T 1433600 -C ::
	mmd -i $(BUILD)/llm.img ::/EFI ::/EFI/BOOT
	mcopy -i $(BUILD)/llm.img $(BUILD)/BOOTX64.EFI ::/EFI/BOOT/BOOTX64.EFI
	mcopy -i $(BUILD)/llm.img "$(MODEL)" ::/MODEL.BIN
	printf '%s\n' "$$CMDLINE" > $(BUILD)/LLM.CFG
	mcopy -i $(BUILD)/llm.img $(BUILD)/LLM.CFG ::/LLM.CFG

# A zero sector count in a UEFI El Torito entry extends to the end of the
# device. The full FAT image is larger than the 16-bit sector count field.
os-iso: image
	xorriso -as mkisofs -quiet -o $(BUILD)/llm.iso -e EFI.IMG -no-emul-boot \
	    -boot-load-size 0 -graft-points EFI.IMG=$(BUILD)/llm.img

os-run: image
	cp "$(OVMF)/OVMF_VARS_4M.fd" $(BUILD)/vars.fd
	$(QEMU) -machine q35 -cpu max -m $(RAM) -smp $(SMP) -nic none -monitor none \
	    -drive if=pflash,format=raw,readonly=on,file="$(OVMF)/OVMF_CODE_4M.fd" \
	    -drive if=pflash,format=raw,file=$(BUILD)/vars.fd \
	    -drive if=virtio,format=raw,readonly=on,file=$(BUILD)/llm.img \
	    -serial stdio $(if $(DISPLAY_VM),,-display none) $(QEMU_FLAGS)

check-boot: os
	$(MAKE) image BUILD=$(BUILD)/check CMDLINE=''
	python3 test_boot.py $(BUILD)/check/llm.img "$(OVMF)"
	$(MAKE) os-iso BUILD=$(BUILD)/check CMDLINE='raw=1 prompt="The capital of France is" max_tokens=1 threads=2 ctx=128 print_tokens=1 shutdown=1'
	python3 test_boot.py $(BUILD)/check/llm.iso "$(OVMF)"
