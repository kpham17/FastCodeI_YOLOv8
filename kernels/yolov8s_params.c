#include "conv_internal.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const struct {
    const char *name;
    conv2d_spec spec;
} expected_layers[] = {
#define P0_CONV(name, cin, cout, k, stride, divisor) {#name, {cin, cout, k, stride}},
#include "yolov8s_p0_layers.def"
#undef P0_CONV
};

static int read_line(FILE *file, char *line, int capacity)
{
    int length = 0;
    int c;
    while ((c = fgetc(file)) != '\n' && c != EOF) {
        if (length == capacity - 1 || c == 0) return 0;
        line[length++] = (char)c;
    }
    if (c != '\n') return 0;
    if (length && line[length - 1] == '\r') --length;
    line[length] = '\0';
    return 1;
}

/* name, Cin, Cout, KH=KW, stride, pad, activation, byte offset, float count */
static int parse_line(char *line, const char *name, size_t fields[8])
{
    char *separator = strchr(line, '\t');
    if (!separator) return 0;
    *separator = '\0';
    if (strcmp(line, name)) return 0;
    const char *p = separator + 1;
    for (size_t i = 0; i < 8; ++i) {
        if (*p < '0' || *p > '9') return 0;
        char *end;
        errno = 0;
        uintmax_t value = strtoumax(p, &end, 10);
        if (errno || value > SIZE_MAX || *end != (i == 7 ? '\0' : '\t'))
            return 0;
        fields[i] = (size_t)value;
        p = end + 1;
    }
    return 1;
}

int conv_layer_load(conv_layer *layer, const char *manifest_path,
                    const char *parameters_path, const char *name)
{
    if (!layer || layer->params || !manifest_path || !parameters_path || !name)
        return MEMORY_BAD_ARGUMENT;
    FILE *manifest = fopen(manifest_path, "rb");
    if (!manifest) return CONV_BAD_PARAMETER_FILE;
    int status = CONV_BAD_PARAMETER_FILE;
    FILE *parameters = NULL;
    float *values = NULL;
    char line[256];
    size_t total_bytes = 0, selected_offset = 0, selected_count = 0;
    conv2d_spec selected_spec = {0};
    conv_activation selected_activation = CONV_IDENTITY;
    if (!read_line(manifest, line, sizeof(line))) goto done;
    int has_scale = strcmp(line, "fastcode-yolov8s-p0-v2") == 0;
    if (!has_scale && strcmp(line, "fastcode-yolov8s-p0-v1")) goto done;
    for (size_t i = 0; i < sizeof(expected_layers) / sizeof(expected_layers[0]); ++i) {
        const char *expected_name = expected_layers[i].name;
        conv2d_spec spec = expected_layers[i].spec;
        size_t channels = (size_t)spec.output_channels;
        size_t weights_per_channel = (size_t)spec.input_channels * spec.kernel_size * spec.kernel_size;
        size_t count = channels * (weights_per_channel + 1 + has_scale);
        size_t fields[8];
        if (!read_line(manifest, line, sizeof(line)) || !parse_line(line, expected_name, fields) ||
            fields[0] != (size_t)spec.input_channels || fields[1] != channels ||
            fields[2] != (size_t)spec.kernel_size || fields[3] != (size_t)spec.stride ||
            fields[4] != (size_t)spec.kernel_size / 2 || fields[5] > CONV_SILU ||
            fields[6] != total_bytes || fields[7] != count)
            goto done;
        if (!strcmp(name, expected_name)) {
            selected_spec = spec;
            selected_activation = (conv_activation)fields[5];
            selected_offset = total_bytes;
            selected_count = count;
        }
        total_bytes += count * sizeof(float);
    }
    if (!selected_count || fgetc(manifest) != EOF || ferror(manifest) ||
        total_bytes > LONG_MAX)
        goto done;

    parameters = fopen(parameters_path, "rb");
    if (!parameters || fseek(parameters, 0, SEEK_END) ||
        ftell(parameters) != (long)total_bytes ||
        fseek(parameters, (long)selected_offset, SEEK_SET))
        goto done;
    values = malloc(selected_count * sizeof(float));
    if (!values) {
        status = CONV_ALLOCATION_FAILED;
        goto done;
    }
    if (fread(values, sizeof(float), selected_count, parameters) != selected_count)
        goto done;
    size_t bias_count = (size_t)selected_spec.output_channels;
    size_t weight_count = selected_count - bias_count * (1 + has_scale);
    const float *shift = values + weight_count;
    status = conv_layer_prepare_affine(layer, selected_spec, selected_activation,
                                       values, weight_count, shift,
                                       has_scale ? shift + bias_count : NULL, bias_count);
done:
    free(values);
    if (parameters) fclose(parameters);
    fclose(manifest);
    return status;
}
