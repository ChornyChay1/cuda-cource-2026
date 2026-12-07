NVCC ?= nvcc
PYTHON ?= python3
COMPUTE_SANITIZER ?= compute-sanitizer
SANITIZER_TIMEOUT ?= 20
ARCH ?= sm_75
BUILD := build/$(ARCH)
NVCCFLAGS := -std=c++17 -O3 -lineinfo -arch=$(ARCH) -Xptxas=-v

COMPUTE_PROGRAMS := alu_saturation warp_divergence global_memory register_spill register_spill_r32 matmul
SANITIZER_PROGRAMS := memcheck racecheck initcheck synccheck
PROGRAMS := $(COMPUTE_PROGRAMS) $(SANITIZER_PROGRAMS)
BINARIES := $(addprefix $(BUILD)/,$(PROGRAMS))
SANITIZER_BINARIES := $(addprefix $(BUILD)/,$(SANITIZER_PROGRAMS))

.PHONY: all check check-sanitizer
all: $(BINARIES)

$(BUILD):
	mkdir -p $@

$(BUILD)/%: compute/%/example.cu compute/bench.cuh Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BUILD)/register_spill_r32: compute/register_spill/example.cu compute/bench.cuh Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) --maxrregcount=32 $< -o $@

$(BUILD)/matmul: compute/matmul/example.cu compute/bench.cuh Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcublas

$(SANITIZER_BINARIES): $(BUILD)/%: sanitizer/%/example.cu Makefile | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $< -o $@

# Без --broken: здесь проверяем исправленные программы, а не диагностику ошибок.
check: all
	@set -e; for bin in $(filter-out $(BUILD)/matmul,$(BINARIES)); do echo "=== $$bin ==="; ./$$bin; done
	./$(BUILD)/matmul --check

# Отдельная цель: намеренные ошибки запускаем только по явному запросу.
check-sanitizer: $(SANITIZER_BINARIES)
	$(PYTHON) sanitizer/check.py --build "$(BUILD)" --sanitizer "$(COMPUTE_SANITIZER)" --timeout "$(SANITIZER_TIMEOUT)"
