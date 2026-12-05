#include <immintrin.h>
#include <omp.h>

// Schraudolph exponential approximation
// Magic multiplier: 2^23 / ln(2)
#define MULTIPLIER 12102203.0f
// Exponent bias adjustment offset (127 * 2^23 - C)
// (127 << 23)
#define BIAS_OFFSET 1065353216
#define C_OFFSET 60801

// Sigmoid using Taylor expansion (AVX2 / 256-bit)
// Assume C is multiple of 8 and input/output are 32-byte (or 64-byte) aligned
void taylor_SILU(const float* __restrict__ input, int H, int W, int C, float* __restrict__ output) {
    const int dim = H * W * C;
    const int total_vec8 = dim / 8;
    const int d_iters = total_vec8 / 4; // Total 32-float (128-byte) chunks
    const int d_left  = total_vec8 % 4; // Remaining 8-float vectors (0 to 3)

    #pragma omp parallel
    {
        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();

        // Contiguous block partition across 32-float (128-byte) chunks
        const int base_chunk = d_iters / nthreads;
        const int remainder  = d_iters % nthreads;
        const int start_iter = tid * base_chunk + (tid < remainder ? tid : remainder);
        const int end_iter   = start_iter + base_chunk + (tid < remainder ? 1 : 0);

        // Thread-local pointers offset by 32 floats (128 bytes -> preserves 64-byte cache line alignment)
        const float* input_ptr = input  + (start_iter * 32);
        float* output_ptr      = output + (start_iter * 32);

        // Thread-local AVX2 constants
        const __m256 neg_mask  = _mm256_set1_ps(-0.0f);
        const __m256 log2e     = _mm256_set1_ps(1.4426950408889634f);
        const __m256 ln2       = _mm256_set1_ps(0.6931471805599453f);
        const __m256i exp_bias = _mm256_set1_epi32(BIAS_OFFSET);

        // Taylor Series Coefficients
        const __m256 c1  = _mm256_set1_ps(1.0f);
        __m256 c23; // reused
        const __m256 c4  = _mm256_set1_ps(1.0f / 24.0f);
        const __m256 c5  = _mm256_set1_ps(1.0f / 120.0f);

        // 16 YMM registers (within standard 16-register AVX2 limit -> zero stack spills)
        __m256 ymm0, ymm1, ymm2, ymm3;     // Original x (kept live, no reload!)
        __m256 ymm4, ymm5, ymm6, ymm7;     // 2^k
        __m256 ymm8, ymm9, ymm10, ymm11;   // -x and r
        __m256 ymm12, ymm13, ymm14, ymm15; // k, Taylor poly, denom, rcp

        for (int i = start_iter; i < end_iter; ++i) {
            // 1. Load 32 floats (4 x 8) and keep ymm0..3 live until final multiply
            ymm0 = _mm256_load_ps(input_ptr);
            ymm1 = _mm256_load_ps(input_ptr + 8);
            ymm2 = _mm256_load_ps(input_ptr + 16);
            ymm3 = _mm256_load_ps(input_ptr + 24);

            // 2. Negate via bitwise XOR
            ymm8  = _mm256_xor_ps(ymm0, neg_mask);
            ymm9  = _mm256_xor_ps(ymm1, neg_mask);
            ymm10 = _mm256_xor_ps(ymm2, neg_mask);
            ymm11 = _mm256_xor_ps(ymm3, neg_mask);

            // 3. k = round(-x * log2e)
            ymm12 = _mm256_mul_ps(ymm8,  log2e);
            ymm13 = _mm256_mul_ps(ymm9,  log2e);
            ymm14 = _mm256_mul_ps(ymm10, log2e);
            ymm15 = _mm256_mul_ps(ymm11, log2e);

            // Convert to int (rounds automatically) -> stored in ymm4..7 to preserve ymm0..3
            ymm4 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm12));
            ymm5 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm13));
            ymm6 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm14));
            ymm7 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm15));

            // Convert back to float for argument reduction
            ymm12 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm4));
            ymm13 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm5));
            ymm14 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm6));
            ymm15 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm7));

            // Compute 2^k via bit manipulation in IEEE floating-point format
            ymm4 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(ymm4), 23));
            ymm5 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(ymm5), 23));
            ymm6 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(ymm6), 23));
            ymm7 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(ymm7), 23));

            ymm4 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(ymm4), exp_bias));
            ymm5 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(ymm5), exp_bias));
            ymm6 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(ymm6), exp_bias));
            ymm7 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(ymm7), exp_bias));

            // 4. Argument reduction: r = -x - k * ln2
            ymm8  = _mm256_fnmadd_ps(ymm12, ln2, ymm8);
            ymm9  = _mm256_fnmadd_ps(ymm13, ln2, ymm9);
            ymm10 = _mm256_fnmadd_ps(ymm14, ln2, ymm10);
            ymm11 = _mm256_fnmadd_ps(ymm15, ln2, ymm11);

            // 5. Horner's Scheme for Taylor Series: e^r = 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120)))))
            // Stage 4 (i = 4)
            ymm12 = _mm256_fmadd_ps(ymm8,  c5, c4);
            ymm13 = _mm256_fmadd_ps(ymm9,  c5, c4);
            ymm14 = _mm256_fmadd_ps(ymm10, c5, c4);
            ymm15 = _mm256_fmadd_ps(ymm11, c5, c4);

            // Stage 3 (i = 3)
            c23 = _mm256_set1_ps(1.0f / 6.0f);
            ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c23);
            ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c23);
            ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c23);
            ymm15 = _mm256_fmadd_ps(ymm11, ymm15, c23);

            // Stage 2 (i = 2)
            c23 = _mm256_set1_ps(0.5f);
            ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c23);
            ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c23);
            ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c23);
            ymm15 = _mm256_fmadd_ps(ymm11, ymm15, c23);

            // Stage 1 (i = 1)
            ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c1);
            ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c1);
            ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c1);
            ymm15 = _mm256_fmadd_ps(ymm11, ymm15, c1);

            // Stage 0 (i = 0) -> Yields e^r
            ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c1);
            ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c1);
            ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c1);
            ymm15 = _mm256_fmadd_ps(ymm11, ymm15, c1);

            // Denominator = 1 + (2^k * e^r)
            ymm12 = _mm256_fmadd_ps(ymm12, ymm4, c1);
            ymm13 = _mm256_fmadd_ps(ymm13, ymm5, c1);
            ymm14 = _mm256_fmadd_ps(ymm14, ymm6, c1);
            ymm15 = _mm256_fmadd_ps(ymm15, ymm7, c1);

            // 6. AVX-512VL 256-bit 14-bit Reciprocal (vrcp14ps)
            ymm12 = _mm256_rcp14_ps(ymm12);
            ymm13 = _mm256_rcp14_ps(ymm13);
            ymm14 = _mm256_rcp14_ps(ymm14);
            ymm15 = _mm256_rcp14_ps(ymm15);

            // 7. Final Output: x * sigmoid(x) using original ymm0..3
            ymm0 = _mm256_mul_ps(ymm0, ymm12);
            ymm1 = _mm256_mul_ps(ymm1, ymm13);
            ymm2 = _mm256_mul_ps(ymm2, ymm14);
            ymm3 = _mm256_mul_ps(ymm3, ymm15);

            // Store 32 elements back to memory (aligned)
            _mm256_store_ps(output_ptr,      ymm0);
            _mm256_store_ps(output_ptr + 8,  ymm1);
            _mm256_store_ps(output_ptr + 16, ymm2);
            _mm256_store_ps(output_ptr + 24, ymm3);

            input_ptr  += 32;
            output_ptr += 32;
        }

        // Thread 0 handles the remaining tail vectors (1 to 3 vectors of 8 floats)
        if (tid == 0 && d_left > 0) {
            const float* rem_in = input  + (d_iters * 32);
            float* rem_out      = output + (d_iters * 32);

            switch (d_left) {
                case 3: ymm2 = _mm256_load_ps(rem_in + 16); // fallthrough
                case 2: ymm1 = _mm256_load_ps(rem_in + 8);  // fallthrough
                case 1: ymm0 = _mm256_load_ps(rem_in);
            }
            switch (d_left) {
                case 3: ymm10 = _mm256_xor_ps(ymm2, neg_mask); // fallthrough
                case 2: ymm9  = _mm256_xor_ps(ymm1, neg_mask); // fallthrough
                case 1: ymm8  = _mm256_xor_ps(ymm0, neg_mask);
            }
            switch (d_left) {
                case 3: ymm14 = _mm256_mul_ps(ymm10, log2e); // fallthrough
                case 2: ymm13 = _mm256_mul_ps(ymm9,  log2e); // fallthrough
                case 1: ymm12 = _mm256_mul_ps(ymm8,  log2e);
            }
            switch (d_left) {
                case 3: ymm6 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm14)); // fallthrough
                case 2: ymm5 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm13)); // fallthrough
                case 1: ymm4 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm12));
            }
            switch (d_left) {
                case 3: ymm14 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm6)); // fallthrough
                case 2: ymm13 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm5)); // fallthrough
                case 1: ymm12 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm4));
            }
            switch (d_left) {
                case 3: ymm6 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(ymm6), 23)); // fallthrough
                case 2: ymm5 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(ymm5), 23)); // fallthrough
                case 1: ymm4 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(ymm4), 23));
            }
            switch (d_left) {
                case 3: ymm6 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(ymm6), exp_bias)); // fallthrough
                case 2: ymm5 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(ymm5), exp_bias)); // fallthrough
                case 1: ymm4 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(ymm4), exp_bias));
            }
            switch (d_left) {
                case 3: ymm10 = _mm256_fnmadd_ps(ymm14, ln2, ymm10); // fallthrough
                case 2: ymm9  = _mm256_fnmadd_ps(ymm13, ln2, ymm9);  // fallthrough
                case 1: ymm8  = _mm256_fnmadd_ps(ymm12, ln2, ymm8);
            }
            switch (d_left) {
                case 3: ymm14 = _mm256_fmadd_ps(ymm10, c5, c4); // fallthrough
                case 2: ymm13 = _mm256_fmadd_ps(ymm9,  c5, c4); // fallthrough
                case 1: ymm12 = _mm256_fmadd_ps(ymm8,  c5, c4);
            }
            c23 = _mm256_set1_ps(1.0f / 6.0f);
            switch (d_left) {
                case 3: ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c23); // fallthrough
                case 2: ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c23); // fallthrough
                case 1: ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c23);
            }
            c23 = _mm256_set1_ps(0.5f);
            switch (d_left) {
                case 3: ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c23); // fallthrough
                case 2: ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c23); // fallthrough
                case 1: ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c23);
            }
            switch (d_left) {
                case 3: ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c1); // fallthrough
                case 2: ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c1); // fallthrough
                case 1: ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c1);
            }
            switch (d_left) {
                case 3: ymm14 = _mm256_fmadd_ps(ymm10, ymm14, c1); // fallthrough
                case 2: ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, c1); // fallthrough
                case 1: ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, c1);
            }
            switch (d_left) {
                case 3: ymm14 = _mm256_fmadd_ps(ymm14, ymm6, c1); // fallthrough
                case 2: ymm13 = _mm256_fmadd_ps(ymm13, ymm5, c1); // fallthrough
                case 1: ymm12 = _mm256_fmadd_ps(ymm12, ymm4, c1);
            }
            switch (d_left) {
                case 3: ymm14 = _mm256_rcp14_ps(ymm14); // fallthrough
                case 2: ymm13 = _mm256_rcp14_ps(ymm13); // fallthrough
                case 1: ymm12 = _mm256_rcp14_ps(ymm12);
            }
            switch (d_left) {
                case 3: ymm2 = _mm256_mul_ps(ymm2, ymm14); // fallthrough
                case 2: ymm1 = _mm256_mul_ps(ymm1, ymm13); // fallthrough
                case 1: ymm0 = _mm256_mul_ps(ymm0, ymm12);
            }
            switch (d_left) {
                case 3: _mm256_store_ps(rem_out + 16, ymm2); // fallthrough
                case 2: _mm256_store_ps(rem_out + 8,  ymm1); // fallthrough
                case 1: _mm256_store_ps(rem_out,      ymm0);
            }
        }
    }
}