CC ?= cc
CLANG ?= clang
LLD ?= lld-link
CFLAGS ?= -Oz
COMMON = -std=c11 -Wall -Wextra -fno-math-errno
BOOT = build/BOOTX64.EFI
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
PARALLEL ?= -fopenmp
endif
FASTFLAGS ?= -O3 -fno-unroll-loops -ffp-contract=on

llm-fast: llm.c fast.h neon.h avx2.h
	$(CC) $(COMMON) $(FASTFLAGS) $(SIMD) $(PARALLEL) -DFAST_Q8=1 -DLLM_FAST $< -o $@ $(LDFLAGS)

.PHONY: efi image boot check clean model
model: model.asmbin

model.asmbin:
	sh model.sh

efi: $(BOOT)

$(BOOT): llm.c efi.h
	mkdir -p build
	$(CLANG) --target=x86_64-pc-windows-msvc $(COMMON) $(CFLAGS) -DEFI \
	    -ffreestanding -fno-builtin -mno-red-zone -mno-stack-arg-probe -c $< -o build/llm.obj
	$(LLD) /nodefaultlib /subsystem:efi_application /entry:efi_main /opt:ref \
	    /merge:.rdata=.text /timestamp:0 /out:$@ build/llm.obj
	wc -c $@

image: $(BOOT)
	test -s "$(MODEL)"
	mformat -i build/chat.img -F -T 1433600 -C ::
	mmd -i build/chat.img ::/EFI ::/EFI/BOOT
	mcopy -i build/chat.img $(BOOT) ::/EFI/BOOT/BOOTX64.EFI
	mcopy -i build/chat.img "$(MODEL)" ::/MODEL.BIN

boot: image
	$(QEMU) -machine q35 -cpu max -m 2048 -bios "$(OVMF)" -display none -serial stdio \
	    -monitor none -nic none -drive format=raw,file=build/chat.img,readonly=on,if=virtio

check: llm
	sh tests/check.sh ./llm "$(MODEL)"

.PHONY: check-simd check-fast
check-simd: tests/simd.c neon.h avx2.h
	mkdir -p build
	$(CC) $(COMMON) $(FASTFLAGS) $(SIMD) $< -o build/simd -lm
	./build/simd

check-fast: llm-fast check-simd
	sh tests/check.sh ./llm-fast "$(MODEL)"
	sh tests/fast.sh ./llm-fast "$(MODEL)"

clean:
	rm -f llm llm-q8 llm-fast build/simd build/llm.obj $(BOOT) build/chat.img
