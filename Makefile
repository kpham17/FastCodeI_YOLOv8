CC ?= gcc
CFLAGS ?= -std=c11 -march=native -O3 -mavx2 -mfma -mavx512f -fno-fast-math -ffp-contract=off
LDLIBS ?= -lm
OMPFLAGS ?= -fopenmp
PYTHON ?= python3
TEST_BIN = test_correctness.x test_conv_strided.x benchmark.x
KERNEL_LIB = kernels/libfastkernels.so
KERNEL_SRC = kernels/batchnorm_maxpool_skeleton.c
KERNEL_HEADERS = include/batchnorm.h include/maxpool.h
P0_BUILD = build/p0
P0_AVX = kernels/conv2D_newest.c kernels/conv_layer.c kernels/silu.c kernels/yolov8s_params.c
P0_HEADERS = include/conv2D_newest.h include/conv_layer.h include/silu.h include/silu_v2.h \
	include/yolov8s_p0_layers.def include/memory_layout.h kernels/memory_kernels_internal.h \
	include/fused_conv2d_bn_threaded_L1.h kernels/conv_internal.h
P0_POOL = $(P0_BUILD)/test_p0_pool.x
P0_MEMORY = $(P0_BUILD)/test_p0_memory.x
P0_IMAGE ?= 640
P0_CPU ?= 0
P0_SANFLAGS ?= -std=c11 -O1 -g -march=native -mavx2 -mfma -mavx512f \
	-fno-fast-math -ffp-contract=off -fno-omit-frame-pointer -fsanitize=address,undefined

.PHONY: all test kernels check-p0 check-p0-sanitize benchmark-p0 benchmark-strided benchmark-kernels benchmark-libtorch clean

all: $(TEST_BIN)

test_correctness.x: tests/test_correctness.c $(P0_AVX) $(P0_HEADERS) $(KERNEL_SRC) $(KERNEL_HEADERS)
	$(CC) $(CFLAGS) $(OMPFLAGS) -Iinclude -o $@ $< $(P0_AVX) $(KERNEL_SRC) $(LDLIBS)

test_conv_strided.x: tests/test_conv_strided.c kernels/conv2D_newest.c $(P0_HEADERS)
	$(CC) $(CFLAGS) -Iinclude -o $@ $< kernels/conv2D_newest.c $(LDLIBS)

$(P0_BUILD):
	mkdir -p $@

$(P0_POOL): tests/test_p0_pool.c $(KERNEL_SRC) $(KERNEL_HEADERS) | $(P0_BUILD)
	$(CC) $(CFLAGS) -Iinclude -o $@ $< $(KERNEL_SRC) $(LDLIBS)

benchmark.x benchmark_conv_strided.x: tests/benchmark.c $(P0_AVX) $(P0_HEADERS)
	$(CC) $(CFLAGS) $(OMPFLAGS) -Iinclude -o $@ $< $(P0_AVX) $(LDLIBS)

benchmark-p0: benchmark.x
	taskset -c $(P0_CPU) ./benchmark.x $(P0_IMAGE)

benchmark-strided: benchmark_conv_strided.x
	taskset -c $(P0_CPU) ./benchmark_conv_strided.x $(P0_IMAGE) --views

kernels: $(KERNEL_LIB)

$(KERNEL_LIB): $(KERNEL_SRC) $(KERNEL_HEADERS) $(P0_AVX) $(P0_HEADERS)
	$(CC) $(CFLAGS) $(OMPFLAGS) -Iinclude -fPIC -shared -o $@ $(KERNEL_SRC) $(P0_AVX) $(LDLIBS)

benchmark-kernels: benchmark_batchnorm_maxpool.x
	taskset -c $${KERNEL_CPU:-0} ./benchmark_batchnorm_maxpool.x $${KERNEL_CPU:-0}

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

test: check-p0

check-p0: test_correctness.x test_conv_strided.x $(P0_POOL) $(P0_MEMORY)
	./test_correctness.x
	./test_conv_strided.x
	./$(P0_POOL)
	./$(P0_MEMORY)

check-p0-sanitize: | $(P0_BUILD)
	$(CC) $(P0_SANFLAGS) -Iinclude tests/test_conv_strided.c kernels/conv2D_newest.c $(LDLIBS) -o $(P0_BUILD)/conv_san.x
	$(CC) $(P0_SANFLAGS) $(OMPFLAGS) -Iinclude tests/test_correctness.c $(P0_AVX) $(KERNEL_SRC) $(LDLIBS) -o $(P0_BUILD)/layer_san.x
	$(CC) $(P0_SANFLAGS) -Iinclude tests/test_p0_pool.c $(KERNEL_SRC) $(LDLIBS) -o $(P0_BUILD)/pool_san.x
	$(CC) $(P0_SANFLAGS) -Iinclude tests/test_p0_memory.c $(KERNEL_SRC) $(MEMORY_SRC) $(LDLIBS) -o $(P0_BUILD)/memory_san.x
	./$(P0_BUILD)/conv_san.x
	./$(P0_BUILD)/layer_san.x
	./$(P0_BUILD)/pool_san.x
	./$(P0_BUILD)/memory_san.x --small

clean:
	rm -f $(TEST_BIN) benchmark_conv_strided.x benchmark_batchnorm_maxpool.x \
		benchmark_libtorch_kernels.x \
		$(KERNEL_LIB) $(CHUNK_OBJ) $(CHUNK_LIB) $(CHUNK_TEST_BIN) \
		$(P0_POOL) $(P0_MEMORY) $(P0_BUILD)/conv_san.x $(P0_BUILD)/layer_san.x \
		$(P0_BUILD)/pool_san.x $(P0_BUILD)/memory_san.x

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

bench_chunk_consumers.x: benchmarks/bench_chunk_consumers.c $(CHUNK_HEADER) $(CHUNK_LIB) kernels/conv2D_newest.c $(P0_HEADERS)
	$(CC) $(CFLAGS) -Iinclude $< $(CHUNK_LIB) kernels/conv2D_newest.c -o $@ $(LDLIBS)

bench-chunk-consumers: bench_chunk_consumers.x
	taskset -c $(CHUNK_CPU) ./bench_chunk_consumers.x

check-chunk-sanitize:
	$(CC) -std=c11 -O1 -g -mtune=skylake-avx512 -fno-omit-frame-pointer \
		-fsanitize=address,undefined -Iinclude $(CHUNK_SRC) tests/test_chunk_nhwc.c -o test_chunk_nhwc_sanitize.x
	ASAN_OPTIONS=detect_leaks=1 taskset -c $(CHUNK_CPU) ./test_chunk_nhwc_sanitize.x

all: $(CHUNK_LIB)
kernels: $(CHUNK_LIB)
test: check-chunk

include memory_kernels.mk

$(P0_MEMORY): tests/test_p0_memory.c $(KERNEL_SRC) $(KERNEL_HEADERS) $(MEMORY_LIB) | $(P0_BUILD)
	$(CC) $(CFLAGS) -Iinclude -o $@ $< $(KERNEL_SRC) $(MEMORY_LIB) $(LDLIBS)

P1_BUILD = build/p1
P1_LAYOUT ?= 16
P1_LAYOUT_FLAGS = -DFASTCODE_ACTIVATION_BLOCK=$(P1_LAYOUT) $(P1_POOL_FLAGS)
P1_LIB = $(P1_BUILD)/libyolov8s.so
P1_SRC = kernels/yolov8s.c kernels/yolov8s_blocks.c kernels/yolov8s_pool.c $(P0_AVX) $(KERNEL_SRC) $(MEMORY_SRC)
P1_HDR = include/yolov8s.h kernels/yolov8s_blocks.h $(P0_HEADERS) $(KERNEL_HEADERS) $(MEMORY_HDR) include/fused_conv.h
P1_BLOCK_TEST = $(P1_BUILD)/test_yolov8s_blocks.x
P1_GRAPH_TEST = $(P1_BUILD)/test_yolov8s_graph.x
P1_PARAMS ?= $(P1_BUILD)/pretrained
P1_ALLOC_CHECK = -DP1_COUNT_ALLOCATIONS -Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free,--wrap=posix_memalign,--wrap=aligned_alloc

.PHONY: p1 check-p1 check-p1-sanitize clean-p1
.PHONY: p1-chw32 check-p1-chw32 check-p1-chw32-sanitize check-p1-layout check-p1-layout-sanitize
p1-chw32:
	$(MAKE) p1 P1_BUILD=build/p1-chw32 P1_LAYOUT=32

check-p1-chw32:
	$(MAKE) check-p1 check-p1-layout P1_BUILD=build/p1-chw32 P1_LAYOUT=32

check-p1-chw32-sanitize:
	$(MAKE) check-p1-sanitize check-p1-layout-sanitize P1_BUILD=build/p1-chw32 P1_LAYOUT=32

$(P1_BUILD)/pool_test.x: tests/test_p0_pool.c $(KERNEL_SRC) $(P1_HDR) | $(P1_BUILD)
	$(CC) $(CFLAGS) $(P1_LAYOUT_FLAGS) -Iinclude -o $@ $< $(KERNEL_SRC) $(LDLIBS)

$(P1_BUILD)/memory_test.x: tests/test_p0_memory.c $(KERNEL_SRC) $(MEMORY_SRC) $(P1_HDR) | $(P1_BUILD)
	$(CC) $(CFLAGS) $(P1_LAYOUT_FLAGS) -Iinclude -o $@ $< $(KERNEL_SRC) $(MEMORY_SRC) $(LDLIBS)

check-p1-layout: $(P1_BUILD)/pool_test.x $(P1_BUILD)/memory_test.x
	./$(P1_BUILD)/pool_test.x
	./$(P1_BUILD)/memory_test.x

check-p1-layout-sanitize: | $(P1_BUILD)
	$(CC) $(P0_SANFLAGS) $(P1_LAYOUT_FLAGS) -Iinclude tests/test_p0_pool.c $(KERNEL_SRC) $(LDLIBS) -o $(P1_BUILD)/pool_san.x
	$(CC) $(P0_SANFLAGS) $(P1_LAYOUT_FLAGS) -Iinclude tests/test_p0_memory.c $(KERNEL_SRC) $(MEMORY_SRC) $(LDLIBS) -o $(P1_BUILD)/memory_san.x
	./$(P1_BUILD)/pool_san.x
	./$(P1_BUILD)/memory_san.x --small

p1: $(P1_LIB) $(P1_BLOCK_TEST) $(P1_GRAPH_TEST)

$(P1_BUILD):
	mkdir -p $@

$(P1_LIB): $(P1_SRC) $(P1_HDR) | $(P1_BUILD)
	$(CC) $(CFLAGS) $(P1_LAYOUT_FLAGS) $(OMPFLAGS) -Iinclude -fPIC -shared -o $@ $(P1_SRC) $(LDLIBS)

$(P1_BLOCK_TEST): tests/test_yolov8s_blocks.c $(P1_SRC) $(P1_HDR) | $(P1_BUILD)
	$(CC) $(CFLAGS) $(P1_LAYOUT_FLAGS) $(OMPFLAGS) -Iinclude -Ikernels -o $@ $< $(P1_SRC) $(LDLIBS)

$(P1_GRAPH_TEST): tests/test_yolov8s_graph.c $(P1_SRC) $(P1_HDR) | $(P1_BUILD)
	$(CC) $(CFLAGS) $(P1_LAYOUT_FLAGS) $(OMPFLAGS) $(P1_ALLOC_CHECK) -Iinclude -o $@ $< $(P1_SRC) $(LDLIBS)

check-p1: $(P1_BLOCK_TEST) $(P1_GRAPH_TEST)
	./$(P1_BLOCK_TEST)
	./$(P1_GRAPH_TEST) "$(P1_PARAMS)/params.tsv" "$(P1_PARAMS)/params.f32"

check-p1-sanitize: | $(P1_BUILD)
	$(CC) $(P0_SANFLAGS) $(P1_LAYOUT_FLAGS) $(OMPFLAGS) -Iinclude -Ikernels tests/test_yolov8s_blocks.c $(P1_SRC) $(LDLIBS) -o $(P1_BUILD)/blocks_san.x
	$(CC) $(P0_SANFLAGS) $(P1_LAYOUT_FLAGS) $(OMPFLAGS) -Iinclude tests/test_yolov8s_graph.c $(P1_SRC) $(LDLIBS) -o $(P1_BUILD)/graph_san.x
	./$(P1_BUILD)/blocks_san.x
	./$(P1_BUILD)/graph_san.x "$(P1_PARAMS)/params.tsv" "$(P1_PARAMS)/params.f32"

clean: clean-p1
clean-p1:
	rm -f $(P1_LIB) $(P1_BLOCK_TEST) $(P1_GRAPH_TEST) $(P1_BUILD)/blocks_san.x $(P1_BUILD)/graph_san.x
