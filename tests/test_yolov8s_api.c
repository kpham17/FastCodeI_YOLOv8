#include "yolov8s.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    if (y8_load("/nonexistent-yolov8s-weights") || errno != ENOENT) return 1;
    y8_weights *weights = y8_load(argv[1]);
    if (!weights) return 1;
    if (y8_create(weights, 641, 0) || y8_create(weights, 2048, 16)) return 1;
    y8_context *ctx = y8_create(weights, 640, 0);
    y8_buffer_info info;
    if (!ctx || y8_info(ctx, &info) || !info.arena_bytes || !info.conv_flops ||
        y8_feature(ctx, 15) || y8_run(ctx, NULL, 1, NULL, NULL, NULL) == 0) return 1;
    y8_destroy(ctx);
    y8_unload(weights);
    puts("YOLOv8s lifecycle PASS");
    return 0;
}
