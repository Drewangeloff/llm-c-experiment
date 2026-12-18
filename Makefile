CC ?= cc
CLANG ?= clang
LLD ?= lld-link
CFLAGS ?= -Oz
COMMON = -std=c11 -Wall -Wextra -fno-math-errno
BOOT = build/BOOTX64.EFI
FASTBOOT = build/fast/BOOTX64.EFI
MODEL ?= model.asmbin
QEMU ?= qemu-system-x86_64
OVMF ?= /usr/share/ovmf/OVMF.fd

ifeq ($(shell uname -s),Linux)
LDFLAGS += -Wl,-s,-z,noseparate-code,--build-id=none
else ifeq ($(shell uname -s),Darwin)
LDFLAGS += -Wl,-dead_strip,-x,-no_data_const
endif

llm: llm.c
	$(CC) $(COMMON) $(CFLAGS) $< -o $@ $(LDFLAGS)

llm-q8: llm.c
	$(CC) $(COMMON) $(CFLAGS) -DFAST_Q8=1 $< -o $@ $(LDFLAGS)

ifneq ($(filter arm64 aarch64,$(shell uname -m)),)
SIMD ?= -march=armv8.2-a+dotprod
else
SIMD ?= -mavx2 -mfma -mf16c
endif
ifneq ($(shell uname -s),Darwin)
PARALLEL ?= -pthread
FASTFLAGS ?= -Os -ftree-vectorize -fno-plt -fno-asynchronous-unwind-tables -ffp-contract=off
endif
FASTFLAGS ?= -O3 -fno-unroll-loops -ffp-contract=on

FAST_SRC = llm.c fast.h prefill.h workers.h neon.h avx2.h
llm-fast: $(FAST_SRC)
	$(CC) $(COMMON) $(FASTFLAGS) $(SIMD) $(PARALLEL) -DFAST_Q8=1 -DLLM_FAST $< -o $@ $(LDFLAGS) -lm

build/llm-single: $(FAST_SRC)
	mkdir -p build
	$(CC) $(COMMON) $(FASTFLAGS) $(SIMD) $(PARALLEL) -DFAST_Q8=1 -DLLM_FAST -DPREFILL=1 $< -o $@ $(LDFLAGS) -lm

.PHONY: efi efi-fast image image-fast boot boot-fast check clean model
model: model.asmbin

model.asmbin:
	sh model.sh

efi: $(BOOT)
efi-fast: $(FASTBOOT)

$(FASTBOOT): EFI_FEATURES = -DFAST_Q8=1 -DLLM_FAST
$(BOOT) $(FASTBOOT): llm.c efi.h
	mkdir -p $(@D)
	$(CLANG) --target=x86_64-pc-windows-msvc $(COMMON) $(CFLAGS) -DEFI $(EFI_FEATURES) \
	    -ffreestanding -fno-builtin -mno-red-zone -mno-stack-arg-probe -c $< -o $(@D)/llm.obj
	$(LLD) /nodefaultlib /subsystem:efi_application /entry:efi_main /opt:ref \
	    /merge:.rdata=.text /timestamp:0 /out:$@ $(@D)/llm.obj
	wc -c $@
$(FASTBOOT): fast.h efi_fast.h

image boot: IMG = build/chat.img
image-fast boot-fast: IMG = build/fast.img
image: $(BOOT)
image-fast: $(FASTBOOT)
image image-fast:
	test -s "$(MODEL)"
	mformat -i $(IMG) -F -T 1433600 -C ::
	mmd -i $(IMG) ::/EFI ::/EFI/BOOT
	mcopy -i $(IMG) $< ::/EFI/BOOT/BOOTX64.EFI
	mcopy -i $(IMG) "$(MODEL)" ::/MODEL.BIN

boot: image
boot-fast: image-fast
boot-fast: SMP = -smp 4
boot boot-fast:
	$(QEMU) -machine q35 -cpu max $(SMP) -m 2048 -bios "$(OVMF)" -display none -serial stdio \
	    -monitor none -nic none -drive format=raw,file=$(IMG),readonly=on,if=virtio

check: llm
	sh tests/check.sh ./llm "$(MODEL)"

.PHONY: check-simd check-hosted check-fast
check-simd: tests/simd.c neon.h avx2.h
	mkdir -p build
	$(CC) $(COMMON) $(FASTFLAGS) $(SIMD) $< -o build/simd -lm
	./build/simd

check-hosted: tests/hosted.c $(FAST_SRC)
	mkdir -p build
	$(CC) $(COMMON) $(FASTFLAGS) $(SIMD) $(PARALLEL) -DFAST_Q8=1 -DLLM_FAST $< -o build/hosted -lm
	./build/hosted

check-fast: llm-fast check-simd check-hosted build/llm-single
	sh tests/check.sh ./llm-fast "$(MODEL)"
	sh tests/fast.sh ./llm-fast "$(MODEL)"
	python3 tests/prefill.py --model "$(MODEL)"

clean:
	rm -f llm llm-q8 llm-fast build/llm-single build/simd build/hosted build/llm.obj $(BOOT) build/chat.img
	rm -f build/fast/llm.obj $(FASTBOOT) build/fast.img
