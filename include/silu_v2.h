#include <immintrin.h>

// Exponent bias adjustment offset (127 * 2^23 - C)
// (127 << 23)
#define BIAS_OFFSET 1065353216
#define C_OFFSET 60801
#define LOG2E 1.4426950408889634f
#define LN2 0.6931471805599453f
#define NEGATE_MASK -0.0f

// Addition  latency 4, throughput 0.5 
// Division  slow! latency 11 throughput 5
// Use reciprocal instead(Latency 4) throughput 1
// Multiplication latency 4 throughput 0.5 
// Convert latency 4 throughput 0.5
// bottleneck is the reciprocal which requires 4 independent instructions to maximize
// Need to fix to do 8 things at once

// Sigmoid using Taylor expansion
// Assume C is multiple of 8 and data is aligned
void *taylor_SILU(float* input, int H, int W, int C, float* output){
    int dim = H * W * C;
    int d_iters = (dim / 8) / 8;
    int d_left = (dim / 8) % 8;

    float *input_ptr = input;
    //float* output = (float *)_mm_malloc(dim * sizeof(float), 64);   
    float *output_ptr = output;

    // 32 Vector registers // as tempCan switch out
    __m256 temp1, temp2;
    __m256i temp3 = _mm256_set1_epi32(BIAS_OFFSET);
    __m256 ones = _mm256_set1_ps(1.0f);

    __m256 zmm0, zmm1, zmm2, zmm3, zmm4, zmm5, zmm6, zmm7;
    __m256 zmm8, zmm9, zmm10, zmm11, zmm12, zmm13, zmm14, zmm15;
    __m256 zmm16, zmm17, zmm18, zmm19, zmm20, zmm21, zmm22, zmm23;

    for (int i  = 0; i < d_iters; ++i){
        // load
        zmm0 = _mm256_load_ps(input_ptr);
        zmm1 = _mm256_load_ps(input_ptr + 8);
        zmm2 = _mm256_load_ps(input_ptr + 16);
        zmm3 = _mm256_load_ps(input_ptr + 24);
        zmm4 = _mm256_load_ps(input_ptr + 32);
        zmm5 = _mm256_load_ps(input_ptr + 40);
        zmm6 = _mm256_load_ps(input_ptr + 48);
        zmm7 = _mm256_load_ps(input_ptr + 56);
    
        // 2. Negate via bitwise XOR
        temp1 = _mm256_set1_ps(NEGATE_MASK);
        zmm8  = _mm256_xor_ps(zmm0, temp1);
        zmm9  = _mm256_xor_ps(zmm1, temp1);
        zmm10 = _mm256_xor_ps(zmm2, temp1);
        zmm11 = _mm256_xor_ps(zmm3, temp1);
        zmm12 = _mm256_xor_ps(zmm4, temp1);
        zmm13 = _mm256_xor_ps(zmm5, temp1);
        zmm14 = _mm256_xor_ps(zmm6, temp1);
        zmm15 = _mm256_xor_ps(zmm7, temp1);

        // 3. k = round(-x * temp2)
        temp2 = _mm256_set1_ps(LOG2E);
        zmm16 = _mm256_mul_ps(zmm8,  temp2);
        zmm17 = _mm256_mul_ps(zmm9,  temp2);
        zmm18 = _mm256_mul_ps(zmm10, temp2);
        zmm19 = _mm256_mul_ps(zmm11, temp2);
        zmm20 = _mm256_mul_ps(zmm12, temp2);
        zmm21 = _mm256_mul_ps(zmm13, temp2);
        zmm22 = _mm256_mul_ps(zmm14, temp2);
        zmm23 = _mm256_mul_ps(zmm15, temp2);

        // Convert to int (rounds automatically)
        zmm0 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm16));
        zmm1 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm17));
        zmm2 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm18));
        zmm3 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm19));
        zmm4 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm20));
        zmm5 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm21));
        zmm6 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm22));
        zmm7 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm23));

        // Convert back to float for argument reduction
        zmm16 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm0));
        zmm17 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm1));
        zmm18 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm2));
        zmm19 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm3));
        zmm20 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm4));
        zmm21 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm5));
        zmm22 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm6));
        zmm23 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm7));

        // Compute 2^k via bit manipulation in IEEE floating-point format
        zmm0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm0), 23));
        zmm1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm1), 23));
        zmm2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm2), 23));
        zmm3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm3), 23));
        zmm4 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm4), 23));
        zmm5 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm5), 23));
        zmm6 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm6), 23));
        zmm7 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm7), 23));

        zmm0 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm0), temp3));
        zmm1 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm1), temp3));
        zmm2 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm2), temp3));
        zmm3 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm3), temp3));
        zmm4 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm4), temp3));
        zmm5 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm5), temp3));
        zmm6 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm6), temp3));
        zmm7 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm7), temp3));

        // 4. Argument reduction: r = -x - k * temp2
        temp2 = _mm256_set1_ps(LN2);
        zmm8  = _mm256_fnmadd_ps(zmm16, temp2, zmm8);
        zmm9  = _mm256_fnmadd_ps(zmm17, temp2, zmm9);
        zmm10 = _mm256_fnmadd_ps(zmm18, temp2, zmm10);
        zmm11 = _mm256_fnmadd_ps(zmm19, temp2, zmm11);
        zmm12 = _mm256_fnmadd_ps(zmm20, temp2, zmm12);
        zmm13 = _mm256_fnmadd_ps(zmm21, temp2, zmm13);
        zmm14 = _mm256_fnmadd_ps(zmm22, temp2, zmm14);
        zmm15 = _mm256_fnmadd_ps(zmm23, temp2, zmm15);

        // 5. Horner's Scheme for Taylor Series: e^r = 1 + r*(1 + r*(1/2 + r*(1/6 + r*(1/24 + r*(1/120)))))
        // Stage 4 (i = 4)
        temp1 = _mm256_set1_ps(1.0f / 24.0f);
        temp2 = _mm256_set1_ps(1.0f / 120.0f);
        zmm16 = _mm256_fmadd_ps(zmm8,  temp2, temp1);
        zmm17 = _mm256_fmadd_ps(zmm9,  temp2, temp1);
        zmm18 = _mm256_fmadd_ps(zmm10, temp2, temp1);
        zmm19 = _mm256_fmadd_ps(zmm11, temp2, temp1);
        zmm20 = _mm256_fmadd_ps(zmm12, temp2, temp1);
        zmm21 = _mm256_fmadd_ps(zmm13, temp2, temp1);
        zmm22 = _mm256_fmadd_ps(zmm14, temp2, temp1);
        zmm23 = _mm256_fmadd_ps(zmm15, temp2, temp1);

        // Stage 3 (i = 3)
        temp1 = _mm256_set1_ps(1.0f / 6.0f);
        zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, temp1);
        zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, temp1);
        zmm18 = _mm256_fmadd_ps(zmm10, zmm18, temp1);
        zmm19 = _mm256_fmadd_ps(zmm11, zmm19, temp1);
        zmm20 = _mm256_fmadd_ps(zmm12, zmm20, temp1);
        zmm21 = _mm256_fmadd_ps(zmm13, zmm21, temp1);
        zmm22 = _mm256_fmadd_ps(zmm14, zmm22, temp1);
        zmm23 = _mm256_fmadd_ps(zmm15, zmm23, temp1);

        // Stage 2 (i = 2)
        temp1 = _mm256_set1_ps(0.5f);
        zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, temp1);
        zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, temp1);
        zmm18 = _mm256_fmadd_ps(zmm10, zmm18, temp1);
        zmm19 = _mm256_fmadd_ps(zmm11, zmm19, temp1);
        zmm20 = _mm256_fmadd_ps(zmm12, zmm20, temp1);
        zmm21 = _mm256_fmadd_ps(zmm13, zmm21, temp1);
        zmm22 = _mm256_fmadd_ps(zmm14, zmm22, temp1);
        zmm23 = _mm256_fmadd_ps(zmm15, zmm23, temp1);

        // Stage 1 (i = 1)
        zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, ones);
        zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, ones);
        zmm18 = _mm256_fmadd_ps(zmm10, zmm18, ones);
        zmm19 = _mm256_fmadd_ps(zmm11, zmm19, ones);
        zmm20 = _mm256_fmadd_ps(zmm12, zmm20, ones);
        zmm21 = _mm256_fmadd_ps(zmm13, zmm21, ones);
        zmm22 = _mm256_fmadd_ps(zmm14, zmm22, ones);
        zmm23 = _mm256_fmadd_ps(zmm15, zmm23, ones);

        // Stage 0 (i = 0) -> Yields e^r
        zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, ones);
        zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, ones);
        zmm18 = _mm256_fmadd_ps(zmm10, zmm18, ones);
        zmm19 = _mm256_fmadd_ps(zmm11, zmm19, ones);
        zmm20 = _mm256_fmadd_ps(zmm12, zmm20, ones);
        zmm21 = _mm256_fmadd_ps(zmm13, zmm21, ones);
        zmm22 = _mm256_fmadd_ps(zmm14, zmm22, ones);
        zmm23 = _mm256_fmadd_ps(zmm15, zmm23, ones);

        // Reload x from memory
        zmm8  = _mm256_loadu_ps(input_ptr);
        zmm9  = _mm256_loadu_ps(input_ptr + 8);
        zmm10 = _mm256_loadu_ps(input_ptr + 16);
        zmm11 = _mm256_loadu_ps(input_ptr + 24);
        zmm12 = _mm256_loadu_ps(input_ptr + 32);
        zmm13 = _mm256_loadu_ps(input_ptr + 40);
        zmm14 = _mm256_loadu_ps(input_ptr + 48);
        zmm15 = _mm256_loadu_ps(input_ptr + 56);

        // Denominator = 1 + (2^k * e^r)
        zmm16 = _mm256_fmadd_ps(zmm16, zmm0, ones);
        zmm17 = _mm256_fmadd_ps(zmm17, zmm1, ones);
        zmm18 = _mm256_fmadd_ps(zmm18, zmm2, ones);
        zmm19 = _mm256_fmadd_ps(zmm19, zmm3, ones);
        zmm20 = _mm256_fmadd_ps(zmm20, zmm4, ones);
        zmm21 = _mm256_fmadd_ps(zmm21, zmm5, ones);
        zmm22 = _mm256_fmadd_ps(zmm22, zmm6, ones);
        zmm23 = _mm256_fmadd_ps(zmm23, zmm7, ones);

        // 6. AVX-256 Reciprocal 
        zmm16 = _mm256_rcp14_ps(zmm16);
        zmm17 = _mm256_rcp14_ps(zmm17);
        zmm18 = _mm256_rcp14_ps(zmm18);
        zmm19 = _mm256_rcp14_ps(zmm19);
        // 7. Final Output: x * sigmoid(x)
        zmm0 = _mm256_mul_ps(zmm8,  zmm16);
        zmm1 = _mm256_mul_ps(zmm9,  zmm17);

        zmm20 = _mm256_rcp14_ps(zmm20);
        zmm21 = _mm256_rcp14_ps(zmm21);

        zmm2 = _mm256_mul_ps(zmm10, zmm18);
        zmm3 = _mm256_mul_ps(zmm11, zmm19);

        zmm22 = _mm256_rcp14_ps(zmm22);
        zmm23 = _mm256_rcp14_ps(zmm23);

        zmm4 = _mm256_mul_ps(zmm12, zmm20);
        zmm5 = _mm256_mul_ps(zmm13, zmm21);
        zmm6 = _mm256_mul_ps(zmm14, zmm22);
        zmm7 = _mm256_mul_ps(zmm15, zmm23);

        // Store 128 elements back to memory
        _mm256_storeu_ps(output_ptr,       zmm0);
        _mm256_storeu_ps(output_ptr + 8,  zmm1);
        _mm256_storeu_ps(output_ptr + 16,  zmm2);
        _mm256_storeu_ps(output_ptr + 24,  zmm3);
        _mm256_storeu_ps(output_ptr + 32,  zmm4);
        _mm256_storeu_ps(output_ptr + 40,  zmm5);
        _mm256_storeu_ps(output_ptr + 48,  zmm6);
        _mm256_storeu_ps(output_ptr + 56, zmm7);

        input_ptr  += 64;
        output_ptr += 64;
    }

    // Deal with the remaining use switch to interleave and not have dependency chains

    switch (d_left) {// loads
        case 7: zmm6 = _mm256_loadu_ps(input_ptr + 48);  // fallthrough
        case 6: zmm5 = _mm256_loadu_ps(input_ptr + 40);  // fallthrough
        case 5: zmm4 = _mm256_loadu_ps(input_ptr + 32);  // fallthrough
        case 4: zmm3 = _mm256_loadu_ps(input_ptr + 24);  // fallthrough
        case 3: zmm2 = _mm256_loadu_ps(input_ptr + 16);  // fallthrough
        case 2: zmm1 = _mm256_loadu_ps(input_ptr + 8);  // fallthrough
        case 1: zmm0 = _mm256_loadu_ps(input_ptr);
    }

    temp1 = _mm256_set1_ps(NEGATE_MASK);
    switch (d_left) {    // Negate using xor
        case 7: zmm14 = _mm256_xor_ps(zmm6, temp1); // fallthrough
        case 6: zmm13 = _mm256_xor_ps(zmm5, temp1); // fallthrough
        case 5: zmm12 = _mm256_xor_ps(zmm4, temp1); // fallthrough
        case 4: zmm11 = _mm256_xor_ps(zmm3, temp1); // fallthrough
        case 3: zmm10 = _mm256_xor_ps(zmm2, temp1); // fallthrough
        case 2: zmm9  = _mm256_xor_ps(zmm1, temp1); // fallthrough
        case 1: zmm8  = _mm256_xor_ps(zmm0, temp1);
    }
    // Calculating e^x, Taylor expansion centers around x = 0, so adjust to get better accuracy(especially neg values)
    temp2 = _mm256_set1_ps(LOG2E);
    switch (d_left) {    // Step 1: e^x = 2^k * e^r,  k = round(x*temp2), Find k
        case 7: zmm22 = _mm256_mul_ps(zmm14, temp2); // fallthrough
        case 6: zmm21 = _mm256_mul_ps(zmm13, temp2); // fallthrough
        case 5: zmm20 = _mm256_mul_ps(zmm12, temp2); // fallthrough
        case 4: zmm19 = _mm256_mul_ps(zmm11, temp2); // fallthrough
        case 3: zmm18 = _mm256_mul_ps(zmm10, temp2); // fallthrough
        case 2: zmm17 = _mm256_mul_ps(zmm9,  temp2); // fallthrough
        case 1: zmm16 = _mm256_mul_ps(zmm8,  temp2);
    }

    switch (d_left) { // Convert to int to do 2^k while also rounding
        case 7: zmm6 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm22)); // fallthrough
        case 6: zmm5 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm21)); // fallthrough
        case 5: zmm4 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm20)); // fallthrough
        case 4: zmm3 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm19)); // fallthrough
        case 3: zmm2 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm18)); // fallthrough
        case 2: zmm1 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm17)); // fallthrough
        case 1: zmm0 = _mm256_castsi256_ps(_mm256_cvtps_epi32(zmm16));
    }
    
    switch (d_left) { // Convert back to float to finish rounding
        case 7: zmm22 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm6)); // fallthrough
        case 6: zmm21 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm5)); // fallthrough
        case 5: zmm20 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm4)); // fallthrough
        case 4: zmm19 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm3)); // fallthrough
        case 3: zmm18 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm2)); // fallthrough
        case 2: zmm17 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm1)); // fallthrough
        case 1: zmm16 = _mm256_cvtepi32_ps(_mm256_castps_si256(zmm0));
    }

    switch (d_left) {    // shift k to the exponent bits
        case 7: zmm6 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm6), 23)); // fallthrough
        case 6: zmm5 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm5), 23)); // fallthrough
        case 5: zmm4 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm4), 23)); // fallthrough
        case 4: zmm3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm3), 23)); // fallthrough
        case 3: zmm2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm2), 23)); // fallthrough
        case 2: zmm1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm1), 23)); // fallthrough
        case 1: zmm0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zmm0), 23));
    }
    
    switch (d_left) {    // Add the bias
        case 7: zmm6 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm6), temp3)); // fallthrough
        case 6: zmm5 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm5), temp3)); // fallthrough
        case 5: zmm4 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm4), temp3)); // fallthrough
        case 4: zmm3 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm3), temp3)); // fallthrough
        case 3: zmm2 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm2), temp3)); // fallthrough
        case 2: zmm1 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm1), temp3)); // fallthrough
        case 1: zmm0 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(zmm0), temp3));
    }

    switch (d_left) {   // Step 2: e^x = e^(kln2 + r), r = x - kln2  
        case 7: zmm14 = _mm256_fnmadd_ps(zmm22, temp2, zmm14); // fallthrough
        case 6: zmm13 = _mm256_fnmadd_ps(zmm21, temp2, zmm13); // fallthrough
        case 5: zmm12 = _mm256_fnmadd_ps(zmm20, temp2, zmm12); // fallthrough
        case 4: zmm11 = _mm256_fnmadd_ps(zmm19, temp2, zmm11); // fallthrough
        case 3: zmm10 = _mm256_fnmadd_ps(zmm18, temp2, zmm10); // fallthrough
        case 2: zmm9  = _mm256_fnmadd_ps(zmm17, temp2, zmm9);  // fallthrough
        case 1: zmm8  = _mm256_fnmadd_ps(zmm16, temp2, zmm8);
    }
    
    temp1 = _mm256_set1_ps(1.0f / 24.0f);
    temp2 = _mm256_set1_ps(1.0f / 120.0f);
    switch (d_left) {  //Taylor expansion: 1 + r +r^2/2 + r^3/6 + r^4/24+ r^5/120
        // i = 4, 1/24 + r/120      
        case 7: zmm22 = _mm256_fmadd_ps(zmm14, temp2, temp1); // fallthrough
        case 6: zmm21 = _mm256_fmadd_ps(zmm13, temp2, temp1); // fallthrough
        case 5: zmm20 = _mm256_fmadd_ps(zmm12, temp2, temp1); // fallthrough
        case 4: zmm19 = _mm256_fmadd_ps(zmm11, temp2, temp1); // fallthrough
        case 3: zmm18 = _mm256_fmadd_ps(zmm10, temp2, temp1); // fallthrough
        case 2: zmm17 = _mm256_fmadd_ps(zmm9,  temp2, temp1); // fallthrough
        case 1: zmm16 = _mm256_fmadd_ps(zmm8,  temp2, temp1);
    }
    
    temp1 = _mm256_set1_ps(1.0f / 6.0f);
    switch (d_left) {   // i = 3, 1/6 + r/24 + r^2/120 
        case 7: zmm22 = _mm256_fmadd_ps(zmm14, zmm22, temp1); // fallthrough
        case 6: zmm21 = _mm256_fmadd_ps(zmm13, zmm21, temp1); // fallthrough
        case 5: zmm20 = _mm256_fmadd_ps(zmm12, zmm20, temp1); // fallthrough
        case 4: zmm19 = _mm256_fmadd_ps(zmm11, zmm19, temp1); // fallthrough
        case 3: zmm18 = _mm256_fmadd_ps(zmm10, zmm18, temp1); // fallthrough
        case 2: zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, temp1); // fallthrough
        case 1: zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, temp1);
    }   
    
    temp1 = _mm256_set1_ps(0.5f);
    switch (d_left) {    // i = 2, 1/2 + r/6 + r^2/24 + r^3/120
        case 7: zmm22 = _mm256_fmadd_ps(zmm14, zmm22, temp1); // fallthrough
        case 6: zmm21 = _mm256_fmadd_ps(zmm13, zmm21, temp1); // fallthrough
        case 5: zmm20 = _mm256_fmadd_ps(zmm12, zmm20, temp1); // fallthrough
        case 4: zmm19 = _mm256_fmadd_ps(zmm11, zmm19, temp1); // fallthrough
        case 3: zmm18 = _mm256_fmadd_ps(zmm10, zmm18, temp1); // fallthrough
        case 2: zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, temp1); // fallthrough
        case 1: zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, temp1);
    }

    switch (d_left) {    // i = 1, 1 + r/2 + r^2/6 + r^3/24 + r^4/120
        case 7: zmm22 = _mm256_fmadd_ps(zmm14, zmm22, ones); // fallthrough
        case 6: zmm21 = _mm256_fmadd_ps(zmm13, zmm21, ones); // fallthrough
        case 5: zmm20 = _mm256_fmadd_ps(zmm12, zmm20, ones); // fallthrough
        case 4: zmm19 = _mm256_fmadd_ps(zmm11, zmm19, ones); // fallthrough
        case 3: zmm18 = _mm256_fmadd_ps(zmm10, zmm18, ones); // fallthrough
        case 2: zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, ones); // fallthrough
        case 1: zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, ones);

    }

    switch (d_left) {    // i = 0, 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120
        case 7: zmm22 = _mm256_fmadd_ps(zmm14, zmm22, ones); // fallthrough
        case 6: zmm21 = _mm256_fmadd_ps(zmm13, zmm21, ones); // fallthrough
        case 5: zmm20 = _mm256_fmadd_ps(zmm12, zmm20, ones); // fallthrough
        case 4: zmm19 = _mm256_fmadd_ps(zmm11, zmm19, ones); // fallthrough
        case 3: zmm18 = _mm256_fmadd_ps(zmm10, zmm18, ones); // fallthrough
        case 2: zmm17 = _mm256_fmadd_ps(zmm9,  zmm17, ones); // fallthrough
        case 1: zmm16 = _mm256_fmadd_ps(zmm8,  zmm16, ones);
    }

    switch (d_left) {    // Reload x from storage
        case 7: zmm14 = _mm256_loadu_ps(input_ptr + 48);  // fallthrough
        case 6: zmm13 = _mm256_loadu_ps(input_ptr + 40);  // fallthrough
        case 5: zmm12 = _mm256_loadu_ps(input_ptr + 32);  // fallthrough
        case 4: zmm11 = _mm256_loadu_ps(input_ptr + 24);  // fallthrough
        case 3: zmm10 = _mm256_loadu_ps(input_ptr + 16);  // fallthrough
        case 2: zmm9 = _mm256_loadu_ps(input_ptr + 8);  // fallthrough
        case 1: zmm8 = _mm256_loadu_ps(input_ptr);
    }

    switch (d_left) {    // denom calculation
        case 7: zmm22 = _mm256_fmadd_ps(zmm22, zmm6, ones);  // fallthrough
        case 6: zmm21 = _mm256_fmadd_ps(zmm21, zmm5, ones);  // fallthrough
        case 5: zmm20 = _mm256_fmadd_ps(zmm20, zmm4, ones);  // fallthrough
        case 4: zmm19 = _mm256_fmadd_ps(zmm19, zmm3, ones);  // fallthrough
        case 3: zmm18 = _mm256_fmadd_ps(zmm18, zmm2, ones);  // fallthrough
        case 2: zmm17 = _mm256_fmadd_ps(zmm17, zmm1, ones);  // fallthrough
        case 1: zmm16 = _mm256_fmadd_ps(zmm16, zmm0, ones);  // fallthrough
    }
    
    switch (d_left) {    // Find Reciprocal
        case 7: zmm22 = _mm256_rcp14_ps(zmm22); // fallthrough
        case 6: zmm21 = _mm256_rcp14_ps(zmm21); // fallthrough
        case 5: zmm20 = _mm256_rcp14_ps(zmm20); // fallthrough
        case 4: zmm19 = _mm256_rcp14_ps(zmm19); // fallthrough
        case 3: zmm18 = _mm256_rcp14_ps(zmm18); // fallthrough
        case 2: zmm17 = _mm256_rcp14_ps(zmm17); // fallthrough
        case 1: zmm16 = _mm256_rcp14_ps(zmm16);
    }
    
    switch (d_left) {    // Final calculation
        case 7: zmm6 = _mm256_mul_ps(zmm14, zmm22); // fallthrough
        case 6: zmm5 = _mm256_mul_ps(zmm13, zmm21); // fallthrough
        case 5: zmm4 = _mm256_mul_ps(zmm12, zmm20); // fallthrough
        case 4: zmm3 = _mm256_mul_ps(zmm11, zmm19); // fallthrough
        case 3: zmm2 = _mm256_mul_ps(zmm10, zmm18); // fallthrough
        case 2: zmm1 = _mm256_mul_ps(zmm9,  zmm17); // fallthrough
        case 1: zmm0 = _mm256_mul_ps(zmm8,  zmm16);
    }

    switch (d_left) {    // Store outputs
        case 7: _mm256_storeu_ps(output_ptr + 48, zmm6); // fallthrough
        case 6: _mm256_storeu_ps(output_ptr + 40, zmm5); // fallthrough
        case 5: _mm256_storeu_ps(output_ptr + 32, zmm4); // fallthrough
        case 4: _mm256_storeu_ps(output_ptr + 24, zmm3); // fallthrough
        case 3: _mm256_storeu_ps(output_ptr + 16, zmm2); // fallthrough
        case 2: _mm256_storeu_ps(output_ptr + 8, zmm1); // fallthrough
        case 1: _mm256_storeu_ps(output_ptr,      zmm0);
    }
    //return output; 
}

