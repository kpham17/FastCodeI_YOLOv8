E2E_WRAPPED = conv_layer_forward silu_f32 yolov8s_sppf_pool residual_add universal_concat_f32 fused_upconcat_f32
E2E_WRAP_FLAGS = $(foreach symbol,$(E2E_WRAPPED),-Wl$(comma)--wrap=$(symbol))
comma := ,

$(P1_BUILD)/libyolov8s_profile.so: benchmarks/e2e_exp/profile.c $(P1_SRC) $(P1_HDR) | $(P1_BUILD)
	$(CC) $(CFLAGS) $(P1_LAYOUT_FLAGS) $(OMPFLAGS) -Iinclude -fPIC -shared -o $@ benchmarks/e2e_exp/profile.c $(P1_SRC) $(E2E_WRAP_FLAGS) $(LDLIBS)
