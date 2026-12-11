# Build and run everything:   make
# Lint only:                  make lint
# One top-level size:         make test_top ROWS=16 COLS=16
# Tiling driver:              make gemm NUM_ARRAYS=4 ROWS=16 COLS=16
#                             build/gemm_4x16x16/Vmulti_array_top --M 64 --K 512 --N 512 --bw 64
# Model vs. simulation:       make validate
# Figures, CSVs, summary:      make sweeps
VERILATOR ?= verilator
PYTHON ?= python3
ROWS ?= 8
COLS ?= 8
NUM_ARRAYS ?= 4
BUILD := $(CURDIR)/build
VFLAGS := -Wall --cc --exe --build -j 0 -O2 --x-assign unique --x-initial unique
RTL_TOP := $(CURDIR)/rtl/pe.sv $(CURDIR)/rtl/pe_array.sv $(CURDIR)/rtl/systolic_top.sv
RTL_ALL := $(RTL_TOP) $(CURDIR)/rtl/multi_array_top.sv

.PHONY: all test lint test_golden test_pe test_array test_array_all test_top test_top_all \
        test_multi test_multi_all gemm test_gemm test_gemm_all validate sweeps heatmap vivado cublas clean
all: lint test
test: test_golden test_pe test_array_all test_top_all test_multi_all test_gemm_all

quiet = mkdir -p $(BUILD)/logs; \
  if $(MAKE) --no-print-directory $(1) > $(BUILD)/logs/$(2).log 2>&1; then \
    grep -E "PASS|hand check" $(BUILD)/logs/$(2).log; \
  else \
    tail -n 30 $(BUILD)/logs/$(2).log; echo "FAILED: make $(1)  (full log: build/logs/$(2).log)"; exit 1; \
  fi

lint:
	$(VERILATOR) --lint-only -Wall --top-module pe rtl/pe.sv
	$(VERILATOR) --lint-only -Wall --top-module pe_array -GROWS=$(ROWS) -GCOLS=$(COLS) rtl/pe.sv rtl/pe_array.sv
	$(VERILATOR) --lint-only -Wall --top-module systolic_top -GROWS=$(ROWS) -GCOLS=$(COLS) $(RTL_TOP)
	$(VERILATOR) --lint-only -Wall --top-module systolic_top -GROWS=$(ROWS) -GCOLS=$(COLS) -DPERF_COUNTERS $(RTL_TOP)
	$(VERILATOR) --lint-only -Wall --top-module multi_array_top -GNUM_ARRAYS=$(NUM_ARRAYS) \
	  -GROWS=$(ROWS) -GCOLS=$(COLS) -DPERF_COUNTERS $(RTL_ALL)

test_golden:
	mkdir -p $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -o $(BUILD)/test_golden tb/test_golden.cpp
	$(BUILD)/test_golden

test_pe:
	mkdir -p $(BUILD)/pe
	$(VERILATOR) $(VFLAGS) --top-module pe -Mdir $(BUILD)/pe $(CURDIR)/rtl/pe.sv $(CURDIR)/tb/tb_pe.cpp
	$(BUILD)/pe/Vpe

test_array:
	mkdir -p $(BUILD)/array_$(ROWS)x$(COLS)
	$(VERILATOR) $(VFLAGS) --top-module pe_array -GROWS=$(ROWS) -GCOLS=$(COLS) \
	  -CFLAGS "-DROWS=$(ROWS) -DCOLS=$(COLS)" -Mdir $(BUILD)/array_$(ROWS)x$(COLS) \
	  $(CURDIR)/rtl/pe.sv $(CURDIR)/rtl/pe_array.sv $(CURDIR)/tb/tb_pe_array.cpp
	$(BUILD)/array_$(ROWS)x$(COLS)/Vpe_array

# Sizes from the plan, plus non-square and 1-wide edge cases.
ARRAY_SIZES := 1x1 2x2 3x3 4x4 8x8 16x16 32x32 2x5 5x2 4x8 8x2 1x8 8x1
test_array_all:
	@for s in $(ARRAY_SIZES); do \
	  $(call quiet,test_array ROWS=$${s%x*} COLS=$${s#*x},array_$$s); \
	done

# Full top-level test: skew, FSM, drain, latency and counters vs. the golden model.
test_top:
	mkdir -p $(BUILD)/top_$(ROWS)x$(COLS)
	$(VERILATOR) $(VFLAGS) -DPERF_COUNTERS --top-module systolic_top -GROWS=$(ROWS) -GCOLS=$(COLS) \
	  -CFLAGS "-DROWS=$(ROWS) -DCOLS=$(COLS) -DPERF_COUNTERS -I$(CURDIR)/tb" -Mdir $(BUILD)/top_$(ROWS)x$(COLS) \
	  $(RTL_TOP) $(CURDIR)/tb/tb_top.cpp
	$(BUILD)/top_$(ROWS)x$(COLS)/Vsystolic_top

TOP_SIZES := 1x1 2x2 3x5 5x3 8x8 16x16 32x32 1x8 8x1
test_top_all:
	@for s in $(TOP_SIZES); do \
	  $(call quiet,test_top ROWS=$${s%x*} COLS=$${s#*x},top_$$s); \
	done

test_multi:
	mkdir -p $(BUILD)/multi_$(NUM_ARRAYS)x$(ROWS)x$(COLS)
	$(VERILATOR) $(VFLAGS) -DPERF_COUNTERS --top-module multi_array_top \
	  -GNUM_ARRAYS=$(NUM_ARRAYS) -GROWS=$(ROWS) -GCOLS=$(COLS) \
	  -CFLAGS "-DNUM_ARRAYS=$(NUM_ARRAYS) -DROWS=$(ROWS) -DCOLS=$(COLS) -DPERF_COUNTERS -I$(CURDIR)/tb" \
	  -Mdir $(BUILD)/multi_$(NUM_ARRAYS)x$(ROWS)x$(COLS) $(RTL_ALL) $(CURDIR)/tb/tb_multi.cpp
	$(BUILD)/multi_$(NUM_ARRAYS)x$(ROWS)x$(COLS)/Vmulti_array_top

# The three 1,024-PE study configurations, and small and non-square ones.
MULTI_CONFIGS := 1x32x32 4x16x16 16x8x8 2x4x4 3x2x5 8x1x1
test_multi_all:
	@for c in $(MULTI_CONFIGS); do \
	  n=$${c%%x*}; rc=$${c#*x}; \
	  $(call quiet,test_multi NUM_ARRAYS=$$n ROWS=$${rc%x*} COLS=$${rc#*x},multi_$$c); \
	done

GEMM_DIR = $(BUILD)/gemm_$(NUM_ARRAYS)x$(ROWS)x$(COLS)
gemm:
	mkdir -p $(GEMM_DIR)
	$(VERILATOR) $(VFLAGS) -DPERF_COUNTERS --top-module multi_array_top \
	  -GNUM_ARRAYS=$(NUM_ARRAYS) -GROWS=$(ROWS) -GCOLS=$(COLS) \
	  -CFLAGS "-DNUM_ARRAYS=$(NUM_ARRAYS) -DROWS=$(ROWS) -DCOLS=$(COLS) -DPERF_COUNTERS -I$(CURDIR)/tb" \
	  -Mdir $(GEMM_DIR) $(RTL_ALL) $(CURDIR)/tb/run_gemm.cpp

test_gemm: gemm
	$(GEMM_DIR)/Vmulti_array_top --selftest

GEMM_CONFIGS := 1x32x32 4x16x16 16x8x8 3x2x5
test_gemm_all:
	@for c in $(GEMM_CONFIGS); do \
	  n=$${c%%x*}; rc=$${c#*x}; \
	  $(call quiet,test_gemm NUM_ARRAYS=$$n ROWS=$${rc%x*} COLS=$${rc#*x},gemm_$$c); \
	done
validate:
	$(PYTHON) model/validate.py

sweeps:
	$(PYTHON) model/sweeps.py $(if $(FMAX),--fmax $(FMAX))

# PE activity heatmap (poster): a traced build of the host runtime runs one small
# prefill job and one decode job (two tiles per array each, no zeros in A or B)
# and dumps VCDs; model/heatmap.py turns them into results/figures/heatmap*.
HM_ARRAYS ?= 1
HM_ROWS ?= 16
HM_COLS ?= 16
HM_K ?= 32
HM_DIR = $(BUILD)/trace_$(HM_ARRAYS)x$(HM_ROWS)x$(HM_COLS)
HM_PREFILL = $(shell echo $$((2 * $(HM_ARRAYS) * $(HM_ROWS)))),$(HM_K),$(HM_COLS)
HM_DECODE = 1,$(HM_K),$(shell echo $$((2 * $(HM_ARRAYS) * $(HM_COLS))))
hm_args = --nonzero --M $(word 1,$(subst $(comma), ,$(1))) --K $(word 2,$(subst $(comma), ,$(1))) \
          --N $(word 3,$(subst $(comma), ,$(1)))
comma := ,
heatmap:
	mkdir -p $(HM_DIR) $(BUILD)/heatmap
	$(VERILATOR) $(VFLAGS) --trace -DPERF_COUNTERS --top-module multi_array_top \
	  -GNUM_ARRAYS=$(HM_ARRAYS) -GROWS=$(HM_ROWS) -GCOLS=$(HM_COLS) \
	  -CFLAGS "-DNUM_ARRAYS=$(HM_ARRAYS) -DROWS=$(HM_ROWS) -DCOLS=$(HM_COLS) -DPERF_COUNTERS -I$(CURDIR)/tb" \
	  -Mdir $(HM_DIR) $(RTL_ALL) $(CURDIR)/tb/run_gemm.cpp
	$(HM_DIR)/Vmulti_array_top $(call hm_args,$(HM_PREFILL)) --vcd $(BUILD)/heatmap/prefill.vcd
	$(HM_DIR)/Vmulti_array_top $(call hm_args,$(HM_DECODE)) --vcd $(BUILD)/heatmap/decode.vcd
	$(PYTHON) model/heatmap.py --prefill $(BUILD)/heatmap/prefill.vcd --prefill-shape $(HM_PREFILL) \
	  --decode $(BUILD)/heatmap/decode.vcd --decode-shape $(HM_DECODE)

# Vivado out-of-context synth + P&R of pe and the three 1,024-PE configurations,
# then results/vivado.csv and the figures at each configuration's Fmax.
vivado:
	bash scripts/run_vivado.sh

# cuBLAS INT8 baseline (needs an NVIDIA GPU, e.g. a GHC machine): checks cuBLAS
# against the golden model, then times the Llama projections -> results/cublas.csv.
# Not part of `make test`. Override the GPU arch with: make cublas NVCC_ARCH=-arch=sm_75
NVCC ?= nvcc
NVCC_ARCH ?= -arch=native
# GHC's CUDA 11.7 rejects its default gcc (> 11); use g++-11 when it exists (as in asst2).
NVCC_CCBIN ?= $(if $(wildcard /usr/bin/g++-11),-ccbin /usr/bin/g++-11,)
cublas:
	mkdir -p $(BUILD)/cublas results
	$(NVCC) -std=c++17 -O2 $(NVCC_ARCH) $(NVCC_CCBIN) -Itb -o $(BUILD)/cublas/cublas_int8 gpu/cublas_int8.cu -lcublas
	$(BUILD)/cublas/cublas_int8 --out results/cublas.csv

clean:
	rm -rf $(BUILD)
