#pragma once
#include <immintrin.h>
#include <cstdint>


struct XorshiftAVX2 {
    __m256i state;

    XorshiftAVX2(uint32_t seed) {
        state = _mm256_setr_epi32(
            seed ^ 0x12345678, seed ^ 0x87654321,
            seed ^ 0x13579BDF, seed ^ 0x2468ACE0,
            seed ^ 0xCAFEBABE, seed ^ 0xDEADBEEF,
            seed ^ 0x0BADF00D, seed ^ 0xFEEDFACE
        );
    }

    inline __m256i next_u32() {
        __m256i x = state;
        x = _mm256_xor_si256(x, _mm256_slli_epi32(x, 13)); // x ^= x << 13
        x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 17)); // x ^= x >> 17
        x = _mm256_xor_si256(x, _mm256_slli_epi32(x, 5));  // x ^= x << 5
        state = x;
        return x;
    }

    inline __m256 next_float() {
        __m256i u = next_u32();
        
        __m256i mantissa = _mm256_srli_epi32(u, 9);
        
        __m256i one_bits = _mm256_set1_epi32(0x3F800000);
        __m256i float_bits = _mm256_or_si256(mantissa, one_bits);
        
        __m256 f = _mm256_castsi256_ps(float_bits);
        return _mm256_sub_ps(f, _mm256_set1_ps(1.0f));
    }
    inline __m256i next_bounded(uint32_t max_val) {
        __m256i u = next_u32(); 
        __m256i m = _mm256_set1_epi32(max_val);

        __m256i prod_even = _mm256_mul_epu32(u, m);
        __m256i hi_even   = _mm256_srli_epi64(prod_even, 32);

        __m256i u_odd     = _mm256_srli_epi64(u, 32);
        __m256i prod_odd  = _mm256_mul_epu32(u_odd, m);

        return _mm256_blend_epi32(hi_even, prod_odd, 0xAA); // 0xAA = 0b10101010
    }
};