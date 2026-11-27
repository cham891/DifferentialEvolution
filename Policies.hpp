#pragma once

#include <immintrin.h>
#include "DEConfig.hpp"

// ============================================================================
// 1. POLÍTICAS DE LÍMITES (Boundary Handling Policies)
// ============================================================================

// Recorta cualquier gen mutado que se salga de [lb, ub] usando 2 instrucciones SIMD
struct ClampBounds {
    static inline __m256 apply(__m256 v, __m256 lb, __m256 ub) noexcept {
        return _mm256_min_ps(_mm256_max_ps(v, lb), ub);
    }
};

// No aplica restricciones (útil para benchmarks sin caja o ahorro de 2 ciclos)
struct UnconstrainedBounds {
    static inline __m256 apply(__m256 v, __m256 /*lb*/, __m256 /*ub*/) noexcept {
        return v;
    }
};

// ============================================================================
// 2. FUNCIONES OBJETIVO (Black-Box Cost Functions usando BatchView)
// ============================================================================

// Benchmark separable: f(x) = sum_{d=0}^{D-1} x_d^2
struct Sphere {
    inline __m256 operator()(BatchView batch) const noexcept {
        __m256 sum = _mm256_setzero_ps();
        const int D = batch.dimensions();

        for (int d = 0; d < D; ++d) {
            __m256 x = batch.dim(d);
            sum = _mm256_fmadd_ps(x, x, sum);
        }
        return sum;
    }
};

// Benchmark NO separable: f(x) = sum_{d=0}^{D-2} [ 100*(x_{d+1} - x_d^2)^2 + (1 - x_d)^2 ]
struct Rosenbrock {
    inline __m256 operator()(BatchView batch) const noexcept {
        const __m256 c100 = _mm256_set1_ps(100.0f);
        const __m256 c1   = _mm256_set1_ps(1.0f);
        __m256 sum = _mm256_setzero_ps();

        const int D = batch.dimensions();
        for (int d = 0; d < D - 1; ++d) {
            __m256 x_d   = batch.dim(d);
            __m256 x_dp1 = batch.dim(d + 1);

            // t1 = x_{d+1} - x_d^2  (usando FMA negativo: -(x_d * x_d) + x_dp1)
            __m256 t1 = _mm256_fnmadd_ps(x_d, x_d, x_dp1);
            // t2 = 1.0 - x_d
            __m256 t2 = _mm256_sub_ps(c1, x_d);

            // sum += 100 * t1^2 + t2^2
            __m256 term1 = _mm256_mul_ps(c100, _mm256_mul_ps(t1, t1));
            sum = _mm256_fmadd_ps(t2, t2, _mm256_add_ps(sum, term1));
        }
        return sum;
    }
};

struct SumOfSquares {
    inline __m256 operator()(BatchView batch) const noexcept {
        __m256 sum  = _mm256_setzero_ps();
        __m256 idx  = _mm256_set1_ps(1.0f);
        const __m256 step = _mm256_set1_ps(1.0f);
        const int D = batch.dimensions();

        for (int d = 0; d < D; ++d) {
            __m256 x = batch.dim(d);
            __m256 x2 = _mm256_mul_ps(x, x);
            sum = _mm256_fmadd_ps(x2, idx, sum);
            idx = _mm256_add_ps(idx, step); // Suma vectorial en registro (más rápido que set1_ps(d + 1))
        }
        return sum;
    }
};