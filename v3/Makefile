# Third implementation. No artifacts are written to either earlier build.
BUILD ?= ../build/v3
MODEL ?= ../model.asmbin
PYTHON ?= python3
FAST_Q8 ?= 1
CFLAGS ?= -Oz
ARCH ?= -march=native
COMMON = -std=c11 -Wall -Wextra -ffp-contract=off -fno-math-errno -pthread
ifeq ($(shell uname -s),Darwin)
LINK = -Wl,-dead_strip,-x,-no_data_const
else
COMMON += -fno-asynchronous-unwind-tables -fno-plt
LINK = -Wl,-s,-z,noseparate-code,--build-id=none,--gc-sections
endif
ifeq ($(filter $(FAST_Q8),0 1),)
$(error FAST_Q8 must be 0 or 1)
endif

.PHONY: all inference train check check-chat check-train sizes model tiny
all: inference train os
inference: $(BUILD)/llm
train: $(BUILD)/train
model:
	$(MAKE) -C .. model PYTHON=$(PYTHON)

$(BUILD):
	mkdir -p $@
$(BUILD)/.mode-$(FAST_Q8): | $(BUILD)
	rm -f $(BUILD)/.mode-0 $(BUILD)/.mode-1
	touch $@
$(BUILD)/llm: llm.c qmath.h encode.h cli.h ../workers.h Makefile $(BUILD)/.mode-$(FAST_Q8)
	$(CC) $(COMMON) $(CFLAGS) $(ARCH) -DFAST_Q8=$(FAST_Q8) $< -o $@ $(LDFLAGS) $(LINK) -lm
$(BUILD)/train: train.c Makefile | $(BUILD)
	$(CC) $(COMMON) $(CFLAGS) $(ARCH) $< -o $@ $(LDFLAGS) $(LINK) -lm

check: check-chat check-train
check-chat: inference
	$(PYTHON) test_chat.py $(BUILD)/llm "$(MODEL)" $(ASM_LLM)
check-train: train
	$(PYTHON) test_train.py $(BUILD)/train $(ASM_TRAIN)
sizes: all
	wc -c $(BUILD)/llm $(BUILD)/BOOTX64.EFI $(BUILD)/train
# Linux can load ELF programs with just the program headers. Keep the
# normal copies so that tools which need section names can still use them.
tiny: inference train
	strip --strip-section-headers -o $(BUILD)/llm.tiny $(BUILD)/llm
	strip --strip-section-headers -o $(BUILD)/train.tiny $(BUILD)/train
	wc -c $(BUILD)/llm.tiny $(BUILD)/train.tiny
include boot.mk
include pc.mk
