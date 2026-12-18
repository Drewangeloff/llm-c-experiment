# Optional Linux x86-64 build. Link to an external Multiboot C runtime.
KVM ?= ../build/kvm
PC_CC ?= gcc
PCFLAGS = -Oz -ffreestanding -fno-pic -fno-pie -fno-stack-protector -mno-red-zone \
          -fno-asynchronous-unwind-tables -ffp-contract=off -fno-math-errno -Wall
.PHONY: multiboot pc-run pc-iso check-pc
multiboot: $(BUILD)/llm.elf
$(KVM)/config.mak:
	cd $(KVM) && ./configure --arch=x86_64 --disable-werror --cflags=-ffunction-sections
$(BUILD)/llm.elf: pc.mk pc_start.c pc.h pc_io.h pc_chat.h llm.c encode.h qmath.h boot_chat.h \
                  $(KVM)/config.mak $(BUILD)/.mode-$(FAST_Q8)
	$(MAKE) -C $(KVM) -j4 x86/cstart64.o lib/libcflat.a
	$(PC_CC) $(PCFLAGS) -std=gnu11 -mno-sse -mno-sse2 -I$(KVM)/lib -I$(KVM)/lib/x86 \
	    -c pc_start.c -o $(BUILD)/start.o
	$(PC_CC) $(PCFLAGS) -std=c11 -mavx2 -mfma -mf16c -DEFI -DPC -DFAST_Q8=$(FAST_Q8) -c llm.c -o $(BUILD)/pc.o
	# Retain the runtime's indirect exception table during section collection.
	sed 's/[*](\.data\.ex)/KEEP(*(.data.ex))/' $(KVM)/x86/flat.lds > $(BUILD)/pc.lds
	ld -m elf_x86_64 -no-pie -z noexecstack --gc-sections --wrap=setup_libcflat --wrap=__setup_args \
	    --wrap=setup_multiboot --wrap=fwcfg_get_nb_cpus \
	    -T $(BUILD)/pc.lds -o $(BUILD)/pc64.elf $(KVM)/x86/cstart64.o \
	    $(BUILD)/start.o $(BUILD)/pc.o $(KVM)/lib/libcflat.a
	# The startup CPU probe depends on its exception handlers, even under TCG.
	nm $(BUILD)/pc64.elf | awk '/ exception_table_start$$/{s=$$1} / exception_table_end$$/{e=$$1} END{exit !(s && e && s!=e)}'
	objcopy -S -O elf32-i386 $(BUILD)/pc64.elf $@
	grub-file --is-x86-multiboot $@
	wc -c $@

pc-run: multiboot
	$(QEMU) -cpu max -m $(RAM) -smp $(SMP) -nic none -monitor none -no-reboot \
	    -kernel $(BUILD)/llm.elf -initrd "$(MODEL)" -append "$$CMDLINE" \
	    -serial stdio $(if $(DISPLAY_VM),,-display none) $(QEMU_FLAGS)

pc-iso: multiboot
	mkdir -p $(BUILD)/grub/boot/grub
	cp $(BUILD)/llm.elf $(BUILD)/grub/boot/llm.elf
	cp "$(MODEL)" $(BUILD)/grub/boot/model.bin
	python3 grub.py > $(BUILD)/grub/boot/grub/grub.cfg
	grub-mkrescue -o $(BUILD)/multiboot.iso $(BUILD)/grub

check-pc: multiboot
	python3 test_boot.py $(BUILD)/llm.elf "$(MODEL)" direct
	$(MAKE) pc-iso CMDLINE=''
	python3 test_boot.py $(BUILD)/multiboot.iso "$(OVMF)" bios
	python3 test_boot.py $(BUILD)/multiboot.iso "$(OVMF)" efi
