NVCC ?= nvcc
ARCH ?= sm_75
BUILD := build/$(ARCH)
NVCCFLAGS := -std=c++17 -O3 -lineinfo -arch=$(ARCH) -Xptxas=-v

PROGRAMS := alu_saturation warp_divergence global_memory register_spill register_spill_r32 matmul
BINARIES := $(addprefix $(BUILD)/,$(PROGRAMS))

.PHONY: all check
all: $(BINARIES)

$(BUILD):
	mkdir -p $@

$(BUILD)/%: %.cu bench.cuh Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD)/register_spill_r32: register_spill.cu bench.cuh Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) --maxrregcount=32 $< -o $@

$(BUILD)/matmul: matmul.cu bench.cuh Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcublas

check: all
	@set -e; for bin in $(filter-out $(BUILD)/matmul,$(BINARIES)); do echo "=== $$bin ==="; ./$$bin; done
	./$(BUILD)/matmul --check
