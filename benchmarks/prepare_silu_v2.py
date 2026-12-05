#!/usr/bin/env python3
"""Generate stock and minimally guarded SiLU v2 overlays for the P1 benchmark."""

import argparse
import hashlib
from pathlib import Path


STOCK_COMMIT = "619e7c051043df354cd17e9f8d097f4df1cdd82e"
STOCK_SHA256 = "37c1e3909da0089499263301bcb942f1bec4f4330b1a13e514d229230cd9ded0"

STOCK_ADAPTER = """\
#include "silu.h"

#include <limits.h>

#define taylor_SILU silu_v2_stock_kernel
#include "silu_v2.h"
#undef taylor_SILU

/* Keep stock's 32-byte input alignment requirement for the bulk loop and
 * its handling of complete eight-float vectors. */
void silu_f32(const float *input, float *output, size_t count)
{
    const size_t max_chunk = (size_t)INT_MAX & ~(size_t)63;
    while (count > max_chunk) {
        silu_v2_stock_kernel((float *)input, 1, 1, (int)max_chunk, output);
        input += max_chunk;
        output += max_chunk;
        count -= max_chunk;
    }
    silu_v2_stock_kernel((float *)input, 1, 1, (int)count, output);
}
"""

GUARDED_ADAPTER = """\
#include "silu.h"
#include "silu_v2.h"

void silu_f32(const float *input, float *output, size_t count)
{
    taylor_SILU(input, output, count);
}
"""


def guard_header(stock):
    header = stock.decode("ascii")
    header = header.replace(
        "#include <immintrin.h>",
        "#include <immintrin.h>\n#include <math.h>\n#include <stddef.h>",
    )
    header = header.replace("_mm256_xor_ps(", "silu_v2_guarded_negate(")
    header = header.replace("_mm256_load_ps(", "_mm256_loadu_ps(")
    header = header.replace(
        "// Sigmoid using Taylor expansion\n"
        "// Assume C is multiple of 8 and data is aligned\n"
        "void *taylor_SILU(float* input, int H, int W, int C, float* output){\n"
        "    int dim = H * W * C;\n"
        "    int d_iters = (dim / 8) / 8;\n"
        "    int d_left = (dim / 8) % 8;\n"
        "\n"
        "    float *input_ptr = input;\n"
        "    //float* output = (float *)_mm_malloc(dim * sizeof(float), 64);   \n",
        """\
/* Phase 2's exponent guard. At the upper bound, k = 128 synthesizes
 * +Inf and the reciprocal is zero. The lower bound keeps k >= -126. */
static inline __m256 silu_v2_guarded_negate(__m256 x, __m256 sign)
{
    const __m256 neg = _mm256_xor_ps(x, sign);
    return _mm256_min_ps(_mm256_set1_ps(88.75f),
                        _mm256_max_ps(_mm256_set1_ps(-87.0f), neg));
}

// Sigmoid using Taylor expansion
static inline void taylor_SILU(const float *input, float *output, size_t count)
{
    const size_t d_iters = count / 64;
    const size_t d_left = (count / 8) % 8;

    const float *input_ptr = input;
""",
    )
    header = header.replace("for (int i  = 0;", "for (size_t i = 0;")
    header = header.replace(
        "    switch (d_left) {   // Step 2: e^x = e^(kln2 + r), r = x - kln2",
        "    temp2 = _mm256_set1_ps(LN2);\n"
        "    switch (d_left) {   // Step 2: e^x = e^(kln2 + r), r = x - kln2",
    )
    header = header.replace(
        "    //return output; \n",
        """\
    for (size_t i = count - count % 8; i < count; ++i) {
        const double x = input[i];
        const double e = exp(-fabs(x));
        output[i] = (float)((x < 0.0 ? x * e : x) / (1.0 + e));
    }
""",
    )
    return header.encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, required=True,
                        help=f"byte-exact include/silu_v2.h from {STOCK_COMMIT}")
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory for stock/ and guarded/ overlays")
    args = parser.parse_args()

    stock = args.stock.read_bytes()
    if hashlib.sha256(stock).hexdigest() != STOCK_SHA256:
        parser.error(f"--stock must match `git show {STOCK_COMMIT}:include/silu_v2.h`")

    variants = (
        ("stock", stock, STOCK_ADAPTER),
        ("guarded", guard_header(stock), GUARDED_ADAPTER),
    )
    for name, header, adapter in variants:
        root = args.out / name
        (root / "include").mkdir(parents=True, exist_ok=True)
        (root / "kernels").mkdir(parents=True, exist_ok=True)
        (root / "include" / "silu_v2.h").write_bytes(header)
        (root / "kernels" / "silu.c").write_bytes(adapter.encode("ascii"))


if __name__ == "__main__":
    main()
