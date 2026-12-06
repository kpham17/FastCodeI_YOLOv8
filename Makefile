OMPFLAGS ?= -fopenmp
LDLIBS ?= -lm
CHW32_FLAGS ?= -std=c11 -O3 -march=native -fno-fast-math -ffp-contract=off
CHW32_SAN_CC ?= clang
CHW32_BUILD ?= build/chw32
CHW32_CPUS ?= 0,2,4,6,8,10,12,14
CHW32_ENV = OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_PLACES=cores
CHW32_SRC = kernels/chw32_conv.c kernels/chw32_memory.c
CHW32_HDR = include/chw32.h include/fused_conv.h include/maxpool.h include/memory_layout.h \
            include/residual_add.h kernels/memory_kernels_internal.h
CHW32_INC = -Iinclude -Itests
RESIDUAL_SRC = kernels/residual_add.c
RESIDUAL_TEST = tests/test_residual_add.c tests/memory_kernel_fixtures.h
RESIDUAL_FLAGS ?= -std=c11 -O3 -mtune=skylake-avx512 -fno-fast-math -ffp-contract=off
SAN_FLAGS = -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined

.PHONY: all test clean chw32 chw32-ceiling check-chw32 check-chw32-edges check-chw32-sanitize
.PHONY: check-residual check-residual-portable check-residual-sanitize

all: yolov8s chw32

test: check-chw32 check-chw32-rgb check-residual

$(CHW32_BUILD):
	mkdir -p $@

$(CHW32_BUILD)/chw32_%.o: kernels/chw32_%.c $(CHW32_HDR) | $(CHW32_BUILD)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) -c $< -o $@

$(CHW32_BUILD)/residual_add.o: $(RESIDUAL_SRC) $(CHW32_HDR) | $(CHW32_BUILD)
	$(CC) $(RESIDUAL_FLAGS) $(CHW32_INC) -c $< -o $@

$(CHW32_BUILD)/libchw32.a: $(CHW32_BUILD)/chw32_conv.o $(CHW32_BUILD)/chw32_memory.o $(CHW32_BUILD)/residual_add.o
	$(AR) rcs $@ $^

$(CHW32_BUILD)/suite.x: tests/chw32_suite.c tests/chw32_workloads.h $(CHW32_BUILD)/libchw32.a
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) $< $(CHW32_BUILD)/libchw32.a $(LDLIBS) -o $@

chw32: $(CHW32_BUILD)/libchw32.a $(CHW32_BUILD)/suite.x

$(CHW32_BUILD)/edges.x: tests/test_chw32_edges.c $(CHW32_HDR) | $(CHW32_BUILD)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) $< $(LDLIBS) -o $@

$(CHW32_BUILD)/memory_edges.x: tests/test_chw32_memory.c $(CHW32_BUILD)/libchw32.a
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $(CHW32_INC) $^ $(LDLIBS) -o $@

check-chw32-edges: $(CHW32_BUILD)/edges.x $(CHW32_BUILD)/memory_edges.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/edges.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/memory_edges.x

check-chw32: chw32 check-chw32-edges
	for size in 640 1024 2048; do $(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/suite.x check $$size 0 || exit; done

check-chw32-sanitize: | $(CHW32_BUILD)
	$(CHW32_SAN_CC) $(CHW32_FLAGS) $(SAN_FLAGS) $(OMPFLAGS) $(CHW32_INC) tests/test_chw32_edges.c $(LDLIBS) -o $(CHW32_BUILD)/edges_san.x
	$(CHW32_SAN_CC) $(CHW32_FLAGS) $(SAN_FLAGS) $(OMPFLAGS) $(CHW32_INC) tests/test_chw32_memory.c $(CHW32_SRC) $(RESIDUAL_SRC) $(LDLIBS) -o $(CHW32_BUILD)/memory_edges_san.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/edges_san.x
	$(CHW32_ENV) taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/memory_edges_san.x

$(CHW32_BUILD)/test_residual_add.x: $(RESIDUAL_TEST) $(CHW32_BUILD)/residual_add.o
	$(CC) $(RESIDUAL_FLAGS) $(CHW32_INC) $< $(CHW32_BUILD)/residual_add.o $(LDLIBS) -o $@

$(CHW32_BUILD)/test_residual_add_cpp.x: tests/test_residual_add_cpp.cpp $(CHW32_BUILD)/residual_add.o
	$(CXX) -std=c++11 $(CHW32_INC) $^ -o $@

check-residual: $(CHW32_BUILD)/test_residual_add.x $(CHW32_BUILD)/test_residual_add_cpp.x
	taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/test_residual_add.x
	$(CHW32_BUILD)/test_residual_add_cpp.x

check-residual-portable: | $(CHW32_BUILD)
	$(CC) $(RESIDUAL_FLAGS) -DMEMORY_PORTABLE $(CHW32_INC) tests/test_residual_add.c $(RESIDUAL_SRC) $(LDLIBS) -o $(CHW32_BUILD)/test_residual_add_portable.x
	taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/test_residual_add_portable.x

check-residual-sanitize: | $(CHW32_BUILD)
	$(CHW32_SAN_CC) $(RESIDUAL_FLAGS) $(SAN_FLAGS) $(CHW32_INC) tests/test_residual_add.c $(RESIDUAL_SRC) $(LDLIBS) -o $(CHW32_BUILD)/test_residual_add_sanitize.x
	ASAN_OPTIONS=detect_leaks=1 taskset -c $(CHW32_CPUS) $(CHW32_BUILD)/test_residual_add_sanitize.x

chw32-ceiling: $(CHW32_BUILD)/ceiling.x

$(CHW32_BUILD)/ceiling.x: benchmarks/chw32_ceiling.c | $(CHW32_BUILD)
	$(CC) $(CHW32_FLAGS) $(OMPFLAGS) $< -o $@

Y8_BUILD ?= build/yolov8s
# Keep kernel instruction placement independent of edits to the inference graph.
Y8_SRC = $(CHW32_SRC) $(RESIDUAL_SRC) inference/yolov8s.c
Y8_ALIGNMENT_FLAGS ?= -falign-functions=32 -falign-loops=32
Y8_HDR = include/yolov8s.h $(CHW32_HDR)
.PHONY: yolov8s
yolov8s: $(Y8_BUILD)/libyolov8s.so $(Y8_BUILD)/test_api.x
$(Y8_BUILD):
	mkdir -p $@
$(Y8_BUILD)/libyolov8s.so: $(Y8_SRC) $(Y8_HDR) | $(Y8_BUILD)
	$(CC) $(CHW32_FLAGS) $(Y8_ALIGNMENT_FLAGS) $(OMPFLAGS) -fPIC -shared -Iinclude $(Y8_SRC) $(LDLIBS) -o $@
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

clean:
	rm -f $(addprefix $(CHW32_BUILD)/,chw32_conv.o chw32_memory.o residual_add.o libchw32.a suite.x \
    edges.x memory_edges.x edges_san.x memory_edges_san.x rgb.x rgb_san.x ceiling.x \
    test_residual_add.x test_residual_add_cpp.x test_residual_add_portable.x test_residual_add_sanitize.x) \
    $(addprefix $(Y8_BUILD)/,libyolov8s.so test_api.x test_sanitize.x)
