#include <immintrin.h>
#include <omp.h>

// Schraudolph exponential approximation
// Magic multiplier: 2^23 / ln(2)
#define MULTIPLIER 12102203.0f
// Exponent bias adjustment offset (127 * 2^23 - C)
// (127 << 23)
#define BIAS_OFFSET 1065353216
#define C_OFFSET 60801

// Sigmoid using Taylor expansion
// Assume C is multiple of 16 and data is 64-byte aligned
float *taylor_SILU(float* input, int H, int W, int C) {
    int dim = H * W * C;
    int total_vec16 = dim / 16;
    int d_iters = total_vec16 / 4; // Total 64-float chunks (4 vectors of 16 floats)
    int d_left  = total_vec16 % 4; // Remaining 16-float vectors (0 to 3)

    float* output = (float *)_mm_malloc(dim * sizeof(float), 64);

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int num_threads = omp_get_num_threads();

        // Partition the 64-float (256-byte) chunks evenly across threads
        int chunk_size = (d_iters + num_threads - 1) / num_threads;
        int start_iter = tid * chunk_size;
        int end_iter   = start_iter + chunk_size;
        if (end_iter > d_iters) {
            end_iter = d_iters;
        }

        // Thread-local pointers offset by 64 floats (256 bytes, 64-byte aligned)
        float *input_ptr  = input  + (start_iter * 64);
        float *output_ptr = output + (start_iter * 64);

        // Thread-local AVX-512 vector constants
        __m512 neg_mask  = _mm512_set1_ps(-0.0f);
        __m512 log2e     = _mm512_set1_ps(1.4426950408889634f);
        __m512 ln2       = _mm512_set1_ps(0.6931471805599453f);
        __m512i exp_bias = _mm512_set1_epi32(BIAS_OFFSET);

        // Taylor Series Coefficients
        __m512 c1  = _mm512_set1_ps(1.0f);
        __m512 c23; // reused
        __m512 c4  = _mm512_set1_ps(1.0f / 24.0f);
        __m512 c5  = _mm512_set1_ps(1.0f / 120.0f);

        // 16 ZMM registers (out of 32 available in AVX-512)
        __m512 zmm0, zmm1, zmm2, zmm3;     // Original x (kept live, no reload!)
        __m512 zmm4, zmm5, zmm6, zmm7;     // 2^k
        __m512 zmm8, zmm9, zmm10, zmm11;   // -x and r
        __m512 zmm16, zmm17, zmm18, zmm19; // k, Taylor poly, denom, rcp

        for (int i = start_iter; i < end_iter; ++i) {
            // 1. Load 64 floats (4 x 16) and keep zmm0..3 untouched until final multiply
            zmm0 = _mm512_load_ps(input_ptr);
            zmm1 = _mm512_load_ps(input_ptr + 16);
            zmm2 = _mm512_load_ps(input_ptr + 32);
            zmm3 = _mm512_load_ps(input_ptr + 48);

            // 2. Negate via bitwise XOR
            zmm8  = _mm512_xor_ps(zmm0, neg_mask);
            zmm9  = _mm512_xor_ps(zmm1, neg_mask);
            zmm10 = _mm512_xor_ps(zmm2, neg_mask);
            zmm11 = _mm512_xor_ps(zmm3, neg_mask);

            // 3. k = round(-x * log2e)
            zmm16 = _mm512_mul_ps(zmm8,  log2e);
            zmm17 = _mm512_mul_ps(zmm9,  log2e);
            zmm18 = _mm512_mul_ps(zmm10, log2e);
            zmm19 = _mm512_mul_ps(zmm11, log2e);

            // Convert to int (rounds automatically) -> stored in zmm4..7 to preserve zmm0..3
            zmm4 = _mm512_castsi512_ps(_mm512_cvtps_epi32(zmm16));
            zmm5 = _mm512_castsi512_ps(_mm512_cvtps_epi32(zmm17));
            zmm6 = _mm512_castsi512_ps(_mm512_cvtps_epi32(zmm18));
            zmm7 = _mm512_castsi512_ps(_mm512_cvtps_epi32(zmm19));

            // Convert back to float for argument reduction
            zmm16 = _mm512_cvtepi32_ps(_mm512_castps_si512(zmm4));
            zmm17 = _mm512_cvtepi32_ps(_mm512_castps_si512(zmm5));
            zmm18 = _mm512_cvtepi32_ps(_mm512_castps_si512(zmm6));
            zmm19 = _mm512_cvtepi32_ps(_mm512_castps_si512(zmm7));

            // Compute 2^k via bit manipulation in IEEE floating-point format
            zmm4 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_castps_si512(zmm4), 23));
            zmm5 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_castps_si512(zmm5), 23));
            zmm6 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_castps_si512(zmm6), 23));
            zmm7 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_castps_si512(zmm7), 23));

            zmm4 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(zmm4), exp_bias));
            zmm5 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(zmm5), exp_bias));
            zmm6 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(zmm6), exp_bias));
            zmm7 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(zmm7), exp_bias));

            // 4. Argument reduction: r = -x - k * ln2
            zmm8  = _mm512_fnmadd_ps(zmm16, ln2, zmm8);
            zmm9  = _mm512_fnmadd_ps(zmm17, ln2, zmm9);
            zmm10 = _mm512_fnmadd_ps(zmm18, ln2, zmm10);
            zmm11 = _mm512_fnmadd_ps(zmm19, ln2, zmm11);

            // 5. Horner's Scheme for Taylor Series: e^r
            // Stage 4 (i = 4)
            zmm16 = _mm512_fmadd_ps(zmm8,  c5, c4);
            zmm17 = _mm512_fmadd_ps(zmm9,  c5, c4);
            zmm18 = _mm512_fmadd_ps(zmm10, c5, c4);
            zmm19 = _mm512_fmadd_ps(zmm11, c5, c4);

            // Stage 3 (i = 3)
            c23 = _mm512_set1_ps(1.0f / 6.0f);
            zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c23);
            zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c23);
            zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c23);
            zmm19 = _mm512_fmadd_ps(zmm11, zmm19, c23);

            // Stage 2 (i = 2)
            c23 = _mm512_set1_ps(0.5f);
            zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c23);
            zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c23);
            zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c23);
            zmm19 = _mm512_fmadd_ps(zmm11, zmm19, c23);

            // Stage 1 (i = 1)
            zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c1);
            zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c1);
            zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c1);
            zmm19 = _mm512_fmadd_ps(zmm11, zmm19, c1);

            // Stage 0 (i = 0) -> Yields e^r
            zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c1);
            zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c1);
            zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c1);
            zmm19 = _mm512_fmadd_ps(zmm11, zmm19, c1);

            // Denominator = 1 + (2^k * e^r)
            zmm16 = _mm512_fmadd_ps(zmm16, zmm4, c1);
            zmm17 = _mm512_fmadd_ps(zmm17, zmm5, c1);
            zmm18 = _mm512_fmadd_ps(zmm18, zmm6, c1);
            zmm19 = _mm512_fmadd_ps(zmm19, zmm7, c1);

            // 6. AVX-512 14-bit Reciprocal (rcp14)
            zmm16 = _mm512_rcp14_ps(zmm16);
            zmm17 = _mm512_rcp14_ps(zmm17);
            zmm18 = _mm512_rcp14_ps(zmm18);
            zmm19 = _mm512_rcp14_ps(zmm19);

            // 7. Final Output: x * sigmoid(x) using original zmm0..3
            zmm0 = _mm512_mul_ps(zmm0, zmm16);
            zmm1 = _mm512_mul_ps(zmm1, zmm17);
            zmm2 = _mm512_mul_ps(zmm2, zmm18);
            zmm3 = _mm512_mul_ps(zmm3, zmm19);

            // Store 64 elements back to memory (aligned)
            _mm512_store_ps(output_ptr,      zmm0);
            _mm512_store_ps(output_ptr + 16, zmm1);
            _mm512_store_ps(output_ptr + 32, zmm2);
            _mm512_store_ps(output_ptr + 48, zmm3);

            input_ptr  += 64;
            output_ptr += 64;
        }

        // Thread 0 handles the remaining tail vectors (1 to 3 vectors of 16 floats)
        if (tid == 0 && d_left > 0) {
            float *rem_in  = input  + (d_iters * 64);
            float *rem_out = output + (d_iters * 64);

            switch (d_left) {
                case 3: zmm2 = _mm512_load_ps(rem_in + 32); // fallthrough
                case 2: zmm1 = _mm512_load_ps(rem_in + 16); // fallthrough
                case 1: zmm0 = _mm512_load_ps(rem_in);
            }
            switch (d_left) {
                case 3: zmm10 = _mm512_xor_ps(zmm2, neg_mask); // fallthrough
                case 2: zmm9  = _mm512_xor_ps(zmm1, neg_mask); // fallthrough
                case 1: zmm8  = _mm512_xor_ps(zmm0, neg_mask);
            }
            switch (d_left) {
                case 3: zmm18 = _mm512_mul_ps(zmm10, log2e); // fallthrough
                case 2: zmm17 = _mm512_mul_ps(zmm9,  log2e); // fallthrough
                case 1: zmm16 = _mm512_mul_ps(zmm8,  log2e);
            }
            switch (d_left) {
                case 3: zmm6 = _mm512_castsi512_ps(_mm512_cvtps_epi32(zmm18)); // fallthrough
                case 2: zmm5 = _mm512_castsi512_ps(_mm512_cvtps_epi32(zmm17)); // fallthrough
                case 1: zmm4 = _mm512_castsi512_ps(_mm512_cvtps_epi32(zmm16));
            }
            switch (d_left) {
                case 3: zmm18 = _mm512_cvtepi32_ps(_mm512_castps_si512(zmm6)); // fallthrough
                case 2: zmm17 = _mm512_cvtepi32_ps(_mm512_castps_si512(zmm5)); // fallthrough
                case 1: zmm16 = _mm512_cvtepi32_ps(_mm512_castps_si512(zmm4));
            }
            switch (d_left) {
                case 3: zmm6 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_castps_si512(zmm6), 23)); // fallthrough
                case 2: zmm5 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_castps_si512(zmm5), 23)); // fallthrough
                case 1: zmm4 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_castps_si512(zmm4), 23));
            }
            switch (d_left) {
                case 3: zmm6 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(zmm6), exp_bias)); // fallthrough
                case 2: zmm5 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(zmm5), exp_bias)); // fallthrough
                case 1: zmm4 = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(zmm4), exp_bias));
            }
            switch (d_left) {
                case 3: zmm10 = _mm512_fnmadd_ps(zmm18, ln2, zmm10); // fallthrough
                case 2: zmm9  = _mm512_fnmadd_ps(zmm17, ln2, zmm9);  // fallthrough
                case 1: zmm8  = _mm512_fnmadd_ps(zmm16, ln2, zmm8);
            }
            switch (d_left) {
                case 3: zmm18 = _mm512_fmadd_ps(zmm10, c5, c4); // fallthrough
                case 2: zmm17 = _mm512_fmadd_ps(zmm9,  c5, c4); // fallthrough
                case 1: zmm16 = _mm512_fmadd_ps(zmm8,  c5, c4);
            }
            c23 = _mm512_set1_ps(1.0f / 6.0f);
            switch (d_left) {
                case 3: zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c23); // fallthrough
                case 2: zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c23); // fallthrough
                case 1: zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c23);
            }
            c23 = _mm512_set1_ps(0.5f);
            switch (d_left) {
                case 3: zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c23); // fallthrough
                case 2: zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c23); // fallthrough
                case 1: zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c23);
            }
            switch (d_left) {
                case 3: zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c1); // fallthrough
                case 2: zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c1); // fallthrough
                case 1: zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c1);
            }
            switch (d_left) {
                case 3: zmm18 = _mm512_fmadd_ps(zmm10, zmm18, c1); // fallthrough
                case 2: zmm17 = _mm512_fmadd_ps(zmm9,  zmm17, c1); // fallthrough
                case 1: zmm16 = _mm512_fmadd_ps(zmm8,  zmm16, c1);
            }
            switch (d_left) {
                case 3: zmm18 = _mm512_fmadd_ps(zmm18, zmm6, c1); // fallthrough
                case 2: zmm17 = _mm512_fmadd_ps(zmm17, zmm5, c1); // fallthrough
                case 1: zmm16 = _mm512_fmadd_ps(zmm16, zmm4, c1);
            }
            switch (d_left) {
                case 3: zmm18 = _mm512_rcp14_ps(zmm18); // fallthrough
                case 2: zmm17 = _mm512_rcp14_ps(zmm17); // fallthrough
                case 1: zmm16 = _mm512_rcp14_ps(zmm16);
            }
            switch (d_left) {
                case 3: zmm2 = _mm512_mul_ps(zmm2, zmm18); // fallthrough
                case 2: zmm1 = _mm512_mul_ps(zmm1, zmm17); // fallthrough
                case 1: zmm0 = _mm512_mul_ps(zmm0, zmm16);
            }
            switch (d_left) {
                case 3: _mm512_store_ps(rem_out + 32, zmm2); // fallthrough
                case 2: _mm512_store_ps(rem_out + 16, zmm1); // fallthrough
                case 1: _mm512_store_ps(rem_out,      zmm0);
            }
        }
    }

    return output;
}