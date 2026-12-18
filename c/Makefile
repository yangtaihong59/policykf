# Portable C99 implementation of PolicyKF and classical filter baselines.
#
#   make            Build shared ctypes libraries and PC timing benchmarks
#   make lib        Build static archives (fp64 and fp32) for embedding
#   make test       Run Python ctypes parity suite against Python/PyTorch references
#   make stack      Report per-function and call-graph worst-case stack usage
#   make clean      Remove build outputs
#
# Primary build: gcc -O2 -std=c99 (without -ffast-math).
# Mixed precision (-DPOLICYKF_NET_FLOAT): FP64 KF recursion + FP32 network,
# matching the default PyTorch runtime precision layout.

CC      ?= gcc
BUILD   ?= build
INC     := -Iinclude -Ibench
WARN    := -Wall -Wextra -Werror -Wshadow -Wstrict-prototypes
STD     := -std=c99
O2      := -O2
O3N     := -O3 -march=native -Wno-stringop-overflow
FP32    := -DPOLICYKF_REAL_FLOAT -Wdouble-promotion
MIXED   := -DPOLICYKF_NET_FLOAT -Wdouble-promotion
LIBS    := -lm
PYTHON  ?= python3

LIB_SRC := $(wildcard src/*.c)
HDRS    := $(wildcard include/*.h) bench/policykf_dispatch.h
DISP    := bench/policykf_dispatch.c

all: shared bench

# ---------------- Shared ctypes libraries ----------------
shared: $(BUILD)/libpolicykf_fp64.so $(BUILD)/libpolicykf_fp32.so $(BUILD)/libpolicykf_macs.so \
        $(BUILD)/libpolicykf_o3n_fp64.so $(BUILD)/libpolicykf_o3n_fp32.so $(BUILD)/libpolicykf_mixed.so

$(BUILD)/libpolicykf_fp64.so: $(LIB_SRC) $(DISP) tests/policykf_harness.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) $(INC) -fPIC -shared -o $@ $(LIB_SRC) $(DISP) tests/policykf_harness.c $(LIBS)

$(BUILD)/libpolicykf_fp32.so: $(LIB_SRC) $(DISP) tests/policykf_harness.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) $(FP32) $(INC) -fPIC -shared -o $@ $(LIB_SRC) $(DISP) tests/policykf_harness.c $(LIBS)

$(BUILD)/libpolicykf_mixed.so: $(LIB_SRC) $(DISP) tests/policykf_harness.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) $(MIXED) $(INC) -fPIC -shared -o $@ $(LIB_SRC) $(DISP) tests/policykf_harness.c $(LIBS)

$(BUILD)/libpolicykf_o3n_fp64.so: $(LIB_SRC) $(DISP) tests/policykf_harness.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O3N) $(WARN) $(INC) -fPIC -shared -o $@ $(LIB_SRC) $(DISP) tests/policykf_harness.c $(LIBS)

$(BUILD)/libpolicykf_o3n_fp32.so: $(LIB_SRC) $(DISP) tests/policykf_harness.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O3N) $(WARN) $(FP32) $(INC) -fPIC -shared -o $@ $(LIB_SRC) $(DISP) tests/policykf_harness.c $(LIBS)

$(BUILD)/libpolicykf_macs.so: $(LIB_SRC) $(DISP) tests/policykf_harness.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) -DPOLICYKF_MAC_COUNT $(INC) -fPIC -shared -o $@ $(LIB_SRC) $(DISP) tests/policykf_harness.c $(LIBS)

# ---------------- Timing executables ----------------
bench: $(BUILD)/bench_o2_fp64 $(BUILD)/bench_o2_fp32 $(BUILD)/bench_o3n_fp64 $(BUILD)/bench_o3n_fp32 \
       $(BUILD)/bench_macs $(BUILD)/bench_o2_mixed

$(BUILD)/bench_o2_fp64: $(LIB_SRC) $(DISP) bench/bench.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) $(INC) -DBENCH_BUILD='"O2-fp64"' -o $@ $(LIB_SRC) $(DISP) bench/bench.c $(LIBS)

$(BUILD)/bench_o2_fp32: $(LIB_SRC) $(DISP) bench/bench.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) $(FP32) $(INC) -DBENCH_BUILD='"O2-fp32"' -o $@ $(LIB_SRC) $(DISP) bench/bench.c $(LIBS)

$(BUILD)/bench_o3n_fp64: $(LIB_SRC) $(DISP) bench/bench.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O3N) $(WARN) $(INC) -DBENCH_BUILD='"O3native-fp64"' -o $@ $(LIB_SRC) $(DISP) bench/bench.c $(LIBS)

$(BUILD)/bench_o3n_fp32: $(LIB_SRC) $(DISP) bench/bench.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O3N) $(WARN) $(FP32) $(INC) -DBENCH_BUILD='"O3native-fp32"' -o $@ $(LIB_SRC) $(DISP) bench/bench.c $(LIBS)

$(BUILD)/bench_o2_mixed: $(LIB_SRC) $(DISP) bench/bench.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) $(MIXED) $(INC) -DBENCH_BUILD='"O2-mixed"' -o $@ $(LIB_SRC) $(DISP) bench/bench.c $(LIBS)

$(BUILD)/bench_macs: $(LIB_SRC) $(DISP) bench/bench.c $(HDRS) | $(BUILD)
	$(CC) $(STD) $(O2) $(WARN) -DPOLICYKF_MAC_COUNT $(INC) -DBENCH_BUILD='"O2-fp64-macs"' -o $@ $(LIB_SRC) $(DISP) bench/bench.c $(LIBS)

# ---------------- Static archives (for embedding) ----------------
lib: $(BUILD)/fp64/libpolicykf.a $(BUILD)/fp32/libpolicykf.a

$(BUILD)/fp64/libpolicykf.a: $(LIB_SRC) $(HDRS) | $(BUILD)
	mkdir -p $(BUILD)/fp64
	cd $(BUILD)/fp64 && for f in $(LIB_SRC); do $(CC) $(STD) $(O2) $(WARN) $(addprefix -I../../,include) -c ../../$$f || exit 1; done
	ar rcs $@ $(BUILD)/fp64/*.o

$(BUILD)/fp32/libpolicykf.a: $(LIB_SRC) $(HDRS) | $(BUILD)
	mkdir -p $(BUILD)/fp32
	cd $(BUILD)/fp32 && for f in $(LIB_SRC); do $(CC) $(STD) $(O2) $(WARN) $(FP32) $(addprefix -I../../,include) -c ../../$$f || exit 1; done
	ar rcs $@ $(BUILD)/fp32/*.o

# ---------------- Stack usage analysis ----------------
stack: | $(BUILD)
	mkdir -p $(BUILD)/stack64 $(BUILD)/stack32 $(BUILD)/stackmixed
	cd $(BUILD)/stack64 && for f in $(LIB_SRC); do $(CC) $(STD) $(O2) $(WARN) -I../../include -fstack-usage -fcallgraph-info=su -c ../../$$f || exit 1; done
	cd $(BUILD)/stack32 && for f in $(LIB_SRC); do $(CC) $(STD) $(O2) $(WARN) $(FP32) -I../../include -fstack-usage -fcallgraph-info=su -c ../../$$f || exit 1; done
	cd $(BUILD)/stackmixed && for f in $(LIB_SRC); do $(CC) $(STD) $(O2) $(WARN) $(MIXED) -I../../include -fstack-usage -fcallgraph-info=su -c ../../$$f || exit 1; done
	$(PYTHON) bench/stack_report.py $(BUILD)/stack64 $(BUILD)/stack32 $(BUILD)/stackmixed

# ---------------- Parity tests (C vs Python/PyTorch) ----------------
test: shared
	cd tests/python && PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -q -o addopts="" -p no:cacheprovider test_quick.py
	cd tests/python && PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PYTHON) -m pytest -q -o addopts="" -p no:cacheprovider test_quick_policykf.py test_pref_policykf.py test_export_policykf.py

$(BUILD):
	mkdir -p $(BUILD)

clean:
	rm -rf $(BUILD)

.PHONY: all shared bench lib stack test clean
