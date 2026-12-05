CC ?= gcc
CFLAGS ?= -std=c11 -march=native -O3 -mavx2 -mfma -mavx512f
LDLIBS ?= -lm
OMPFLAGS ?= -fopenmp
SAN_CC ?= clang
PYTHON ?= python3
TEST_BIN = test_correctness.x test_conv_strided.x benchmark.x
HEADERS = include/conv2D.h include/conv2D_nhwc.h include/silu.h include/mmm_4x48.h
KERNEL_LIB = kernels/libfastkernels.so
KERNEL_SRC = kernels/batchnorm_maxpool_skeleton.c
KERNEL_HEADERS = include/batchnorm.h include/maxpool.h

.PHONY: all test kernels benchmark-strided benchmark-kernels benchmark-libtorch benchmark-fused benchmark-maxpool check-upconcat benchmark-upconcat clean

all: $(TEST_BIN)

test_correctness.x: tests/test_correctness.c $(HEADERS)
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

test_conv_strided.x: tests/test_conv_strided.c $(HEADERS)
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

benchmark_conv_strided.x: tests/benchmark_conv_strided.c include/conv2D_nhwc.h include/mmm_4x48.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

benchmark-strided: benchmark_conv_strided.x
	./benchmark_conv_strided.x

benchmark_fused_conv_bn.x: benchmarks/bench_fused_conv_bn.c include/fused_conv2d_bn_threaded_L1.h
	$(CC) $(CFLAGS) -fopenmp -o $@ $< $(LDLIBS)

benchmark-fused: benchmark_fused_conv_bn.x
	taskset -c $${FUSED_CPUS:-0} ./benchmark_fused_conv_bn.x \
		$${FUSED_THREADS:-1} $${FUSED_REPEATS:-9} $${FUSED_KERNEL:-both}

benchmark.x: tests/benchmark.c $(HEADERS)
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ $< $(LDLIBS)

kernels: $(KERNEL_LIB)

$(KERNEL_LIB): $(KERNEL_SRC) $(KERNEL_HEADERS)
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $(KERNEL_SRC)

benchmark-kernels: benchmark_batchnorm_maxpool.x
	taskset -c $${KERNEL_CPU:-0} ./benchmark_batchnorm_maxpool.x $${KERNEL_CPU:-0}

benchmark_maxpool_threaded.x: benchmarks/bench_maxpool_threaded.c include/maxpool.h
	$(CC) $(CFLAGS) -fopenmp -o $@ $< $(LDLIBS)

benchmark-maxpool: benchmark_maxpool_threaded.x
	OMP_PROC_BIND=true OMP_PLACES=cores OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE \
		taskset -c $${MAXPOOL_CPUS:-0} ./benchmark_maxpool_threaded.x \
		$${MAXPOOL_THREADS:-1} $${MAXPOOL_REPEATS:-10000}

TORCH_DIR ?= .venv/lib/python3.6/site-packages/torch
TORCH_CXXFLAGS = -std=c++14 -O3 -D_GLIBCXX_USE_CXX11_ABI=0 \
	-I$(TORCH_DIR)/include -I$(TORCH_DIR)/include/torch/csrc/api/include
TORCH_LDFLAGS = -L$(TORCH_DIR)/lib -Wl,-rpath,$(CURDIR)/$(TORCH_DIR)/lib \
	-ltorch -ltorch_cpu -lc10 -lpthread -ldl

benchmark-libtorch: benchmark_libtorch_kernels.x
	taskset -c $${KERNEL_CPU:-0} ./benchmark_libtorch_kernels.x \
		$${KERNEL_CPU:-0} $${KERNEL_REPEATS:-100000}

benchmark_libtorch_kernels.x: benchmarks/bench_libtorch_kernels.cpp \
		$(KERNEL_SRC) $(KERNEL_HEADERS)
	$(CC) $(CFLAGS) -fPIC -Iinclude -c $(KERNEL_SRC) -o /tmp/batchnorm_maxpool_libtorch.o
	$(CXX) $(TORCH_CXXFLAGS) -Iinclude -o $@ \
		benchmarks/bench_libtorch_kernels.cpp /tmp/batchnorm_maxpool_libtorch.o \
		$(TORCH_LDFLAGS) -lm

benchmark_batchnorm_maxpool.x: benchmarks/bench_batchnorm_maxpool.c $(KERNEL_SRC) $(KERNEL_HEADERS)
	$(CC) $(CFLAGS) -Iinclude -o $@ benchmarks/bench_batchnorm_maxpool.c \
		$(KERNEL_SRC) $(LDLIBS)

test: $(TEST_BIN)
	./test_correctness.x
	./test_conv_strided.x
	./benchmark.x

clean:
	rm -f $(TEST_BIN) benchmark_conv_strided.x benchmark_batchnorm_maxpool.x \
		benchmark_libtorch_kernels.x benchmark_fused_conv_bn.x \
		benchmark_maxpool_threaded.x \
		$(KERNEL_LIB) $(CHUNK_OBJ) $(CHUNK_LIB) $(CHUNK_TEST_BIN)

# Materialized NHWC channel halves; ece020 AVX2 / AVX-512F target.
CHUNK_CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic -mtune=skylake-avx512
CHUNK_CPU ?= 2
CHUNK_SRC = kernels/chunk_nhwc.c
CHUNK_HEADER = include/chunk_nhwc.h
CHUNK_OBJ = kernels/chunk_nhwc.o
CHUNK_LIB = kernels/libchunk_nhwc.a
CHUNK_TEST_BIN = test_chunk_nhwc.x test_chunk_nhwc_cpp.x test_chunk_nhwc_sanitize.x bench_chunk_nhwc.x bench_chunk_consumers.x

.PHONY: chunk check-chunk check-chunk-sanitize bench-chunk bench-chunk-consumers
chunk: $(CHUNK_LIB)

$(CHUNK_OBJ): $(CHUNK_SRC) $(CHUNK_HEADER)
	$(CC) $(CHUNK_CFLAGS) -Iinclude -c $< -o $@

$(CHUNK_LIB): $(CHUNK_OBJ)
	$(AR) rcs $@ $<

test_chunk_nhwc.x: tests/test_chunk_nhwc.c $(CHUNK_HEADER) $(CHUNK_LIB)
	$(CC) $(CHUNK_CFLAGS) -Iinclude $< $(CHUNK_LIB) -o $@

test_chunk_nhwc_cpp.x: tests/test_chunk_nhwc_cpp.cpp $(CHUNK_HEADER) $(CHUNK_LIB)
	$(CXX) -std=c++11 -Wall -Wextra -Wpedantic -Iinclude $< $(CHUNK_LIB) -o $@

check-chunk: test_chunk_nhwc.x test_chunk_nhwc_cpp.x
	taskset -c $(CHUNK_CPU) ./test_chunk_nhwc.x
	taskset -c $(CHUNK_CPU) ./test_chunk_nhwc_cpp.x

bench_chunk_nhwc.x: benchmarks/bench_chunk_nhwc.c $(CHUNK_HEADER) $(CHUNK_LIB)
	$(CC) $(CHUNK_CFLAGS) -Iinclude $< $(CHUNK_LIB) -o $@

bench-chunk: bench_chunk_nhwc.x
	taskset -c $(CHUNK_CPU) ./bench_chunk_nhwc.x 1

bench_chunk_consumers.x: benchmarks/bench_chunk_consumers.c $(CHUNK_HEADER) $(CHUNK_LIB) include/conv2D_nhwc.h include/mmm_4x48.h include/mmm_4x24.h include/silu.h
	$(CC) $(CFLAGS) $(OMPFLAGS) -fno-fast-math -ffp-contract=off -Iinclude $< $(CHUNK_LIB) -o $@ $(LDLIBS)

bench-chunk-consumers: bench_chunk_consumers.x
	taskset -c $(CHUNK_CPU) ./bench_chunk_consumers.x 1

check-chunk-sanitize:
	$(SAN_CC) -std=c11 -O1 -g -mtune=skylake-avx512 -fno-omit-frame-pointer \
		-fsanitize=address,undefined -Iinclude $(CHUNK_SRC) tests/test_chunk_nhwc.c -o test_chunk_nhwc_sanitize.x
	ASAN_OPTIONS=detect_leaks=1 taskset -c $(CHUNK_CPU) ./test_chunk_nhwc_sanitize.x

all: $(CHUNK_LIB)
kernels: $(CHUNK_LIB)
test: check-chunk

include memory_kernels.mk

CHW32_BUILD ?= build/chw32
CHW32_FLAGS ?= -std=c11 -O3 -march=native -fno-fast-math -ffp-contract=off
CHW32_SRC = kernels/chw32_conv.c kernels/chw32_memory.c
CHW32_HDR = include/chw32.h include/fused_conv.h include/maxpool.h include/memory_layout.h kernels/memory_kernels_internal.h
CHW32_ORIG = kernels/batchnorm_maxpool_skeleton.c $(MEMORY_SRC)
CHW32_INC = -Iinclude -Itests
CHW32_CPUS ?= 0,2,4,6,8,10,12,14
CHW32_ENV = OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores
CHW32_SAN_CC ?= clang

.PHONY: chw32 check-chw32-edges check-chw32 check-chw32-sanitize
chw32: $(CHW32_BUILD)/libchw32.a $(CHW32_BUILD)/suite.x
$(CHW32_BUILD):
	mkdir -p $@
$(CHW32_BUILD)/chw32_%.o: kernels/chw32_%.c $(CHW32_HDR) | $(CHW32_BUILD)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) -c $< -o $@
$(CHW32_BUILD)/libchw32.a: $(CHW32_BUILD)/chw32_conv.o $(CHW32_BUILD)/chw32_memory.o $(MEMORY_BUILD)/residual_add.o
	$(AR) rcs $@ $^
$(CHW32_BUILD)/suite.x: tests/chw32_suite.c tests/chw32_workloads.h $(CHW32_BUILD)/libchw32.a $(CHW32_ORIG) $(MEMORY_HDR)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) $< $(CHW32_ORIG) $(CHW32_BUILD)/libchw32.a $(LDLIBS) -o $@
$(CHW32_BUILD)/edges.x: tests/test_chw32_edges.c $(CHW32_HDR) | $(CHW32_BUILD)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) $< $(LDLIBS) -o $@
$(CHW32_BUILD)/memory_edges.x: tests/test_chw32_memory.c $(CHW32_BUILD)/libchw32.a $(KERNEL_SRC)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) $< $(KERNEL_SRC) $(CHW32_BUILD)/libchw32.a $(LDLIBS) -o $@
check-chw32-edges: $(CHW32_BUILD)/edges.x $(CHW32_BUILD)/memory_edges.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/edges.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/memory_edges.x
check-chw32: chw32 check-chw32-edges
	for size in 640 1024 2048; do $(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/suite.x check $$size 0 || exit; done
# Isolate the pooling implementation from the GCC-only legacy BatchNorm asm.
$(CHW32_BUILD)/legacy_pool_san.c: $(KERNEL_SRC) | $(CHW32_BUILD)
	{ printf '#include "maxpool.h"\n'; sed -n '/^int fast_maxpool2d(/,$$p' $<; } > $@
check-chw32-sanitize: $(CHW32_BUILD)/legacy_pool_san.c | $(CHW32_BUILD)
	$(CHW32_SAN_CC) $(CHW32_FLAGS) -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined $(OMPFLAGS) $(CHW32_INC) tests/test_chw32_edges.c $(LDLIBS) -o $(CHW32_BUILD)/edges_san.x
	$(CHW32_SAN_CC) $(CHW32_FLAGS) -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined $(OMPFLAGS) $(CHW32_INC) tests/test_chw32_memory.c $(CHW32_SRC) kernels/residual_add.c $(CHW32_BUILD)/legacy_pool_san.c $(LDLIBS) -o $(CHW32_BUILD)/memory_edges_san.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/edges_san.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/memory_edges_san.x
CHW32_MAIN ?= aec2b9a9706ce2e6eabcd1752db303fe8b6ed993
.PHONY: chw32-original
chw32-original: $(CHW32_BUILD)/original.x
$(CHW32_BUILD)/main_fused.c: Makefile | $(CHW32_BUILD)
	# The pinned main header has one undeclared in_p0 in its 3x3 interior.
	git show $(CHW32_MAIN):include/fused_conv.h | sed \
	-e 's/^void fused_conv_1x1_kernel_chw32(/void original_fused_1x1(/' \
	-e 's/^void fused_conv_3x3_kernel_chw32(/void original_fused_3x3(/' \
	-e '490s/in_p0\[0\]/in_p[0]/' > $@
	grep -q '^void original_fused_3x3(' $@ || { rm -f $@; exit 1; }
$(CHW32_BUILD)/original.x: tests/chw32_suite.c tests/chw32_workloads.h $(CHW32_BUILD)/main_fused.c $(CHW32_BUILD)/libchw32.a $(CHW32_ORIG)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) -DWITH_MAIN_CONV $(CHW32_INC) $< $(CHW32_BUILD)/main_fused.c $(CHW32_ORIG) $(CHW32_BUILD)/libchw32.a $(LDLIBS) -o $@
.PHONY: chw32-ceiling
chw32-ceiling: $(CHW32_BUILD)/ceiling.x
$(CHW32_BUILD)/ceiling.x: benchmarks/chw32_ceiling.c | $(CHW32_BUILD)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $< -o $@

.PHONY: chw32-config
chw32-config:
	@printf 'CC=%s\nCHW32_FLAGS=%s\nOMPFLAGS=%s\nCHW32_MAIN=%s\n' "$(CC)" "$(CHW32_FLAGS)" "$(OMPFLAGS)" "$(CHW32_MAIN)"
	@$(CC) --version

Y8_BUILD ?= build/yolov8s
Y8_SRC = inference/yolov8s.c $(CHW32_SRC) kernels/residual_add.c
Y8_HDR = include/yolov8s.h $(CHW32_HDR) include/residual_add.h
.PHONY: yolov8s
yolov8s: $(Y8_BUILD)/libyolov8s.so $(Y8_BUILD)/test_api.x
$(Y8_BUILD):
	mkdir -p $@
$(Y8_BUILD)/libyolov8s.so: $(Y8_SRC) $(Y8_HDR) | $(Y8_BUILD)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) -fPIC -shared -Iinclude $(Y8_SRC) $(LDLIBS) -o $@
$(Y8_BUILD)/test_api.x: tests/test_yolov8s_api.c $(Y8_BUILD)/libyolov8s.so
	$(CC) -std=c11 -Iinclude $< -L$(Y8_BUILD) -lyolov8s -Wl,-rpath,'$$ORIGIN' -o $@
$(Y8_BUILD)/test_sanitize.x: tests/test_yolov8s_sanitize.c $(Y8_SRC) $(Y8_HDR) | $(Y8_BUILD)
	$(CHW32_SAN_CC) $(CHW32_FLAGS) -O1 -g -fno-omit-frame-pointer $(OMPFLAGS) \
	        -fsanitize=address,undefined -Iinclude $< $(Y8_SRC) $(LDLIBS) -o $@
.PHONY: yolov8s-sanitize
yolov8s-sanitize: $(Y8_BUILD)/test_sanitize.x

.PHONY: check-chw32-rgb check-chw32-rgb-sanitize
check-chw32-rgb: $(CHW32_BUILD)/rgb.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $<
$(CHW32_BUILD)/rgb.x: tests/test_chw32_rgb.c $(CHW32_BUILD)/libchw32.a
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) -Iinclude $^ $(LDLIBS) -o $@
check-chw32-rgb-sanitize: | $(CHW32_BUILD)
	$(CHW32_SAN_CC) $(CHW32_FLAGS) -O1 -g -fno-omit-frame-pointer $(OMPFLAGS) \
	        -fsanitize=address,undefined -Iinclude tests/test_chw32_rgb.c kernels/chw32_conv.c \
	        $(LDLIBS) -o $(CHW32_BUILD)/rgb_san.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/rgb_san.x
