#pragma once

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <random>
#include <vector>
#include <iterator>

#include "AlignedBuffer.hpp"
#include "DEConfig.hpp"
#include "Policies.hpp"
#include "Xorshift.hpp"

template <typename CostFn, typename BoundsPolicy = ClampBounds, typename Rng = XorshiftAVX2>
class DifferentialEvolutionEngine {
private:
    DEConfig cfg_;
    CostFn cost_fn_;

    // Población contigua SoA [D * NP] y fitness [NP], alineados a 32 bytes
    AlignedBuffer<float, 32> population_;
    AlignedBuffer<float, 32> fitness_;

    // Micro-búfer de trabajo en L1D para 8 individuos completos [D * 8]
    AlignedBuffer<float, 32> child_buffer_;

    // Límites replicados en registros/búfer alineado para clamping rápido
    AlignedBuffer<float, 32> lb_vec_;
    AlignedBuffer<float, 32> ub_vec_;

    Rng rng_genes_;
    Rng rng_jrand_;

    void prepare_bounds() {
        for (int d = 0; d < cfg_.dim; ++d) {
            _mm256_store_ps(&lb_vec_[d * 8], _mm256_set1_ps(cfg_.lb[d]));
            _mm256_store_ps(&ub_vec_[d * 8], _mm256_set1_ps(cfg_.ub[d]));
        }
    }

    void initialize_population() {
        const int D = cfg_.dim;
        const int NP = cfg_.np;

        for (int d = 0; d < D; ++d) {
            __m256 xl = _mm256_load_ps(&lb_vec_[d * 8]);
            __m256 xu = _mm256_load_ps(&ub_vec_[d * 8]);
            __m256 diff = _mm256_sub_ps(xu, xl);

            float* dim_ptr = &population_[d * NP];

            // Desenrollado x2 (16 individuos por iteración)
            for (int i = 0; i < NP; i += 16) {
                __m256 v1 = _mm256_fmadd_ps(diff, rng_genes_.next_float(), xl);
                __m256 v2 = _mm256_fmadd_ps(diff, rng_jrand_.next_float(), xl);

                _mm256_store_ps(dim_ptr + i,     v1);
                _mm256_store_ps(dim_ptr + i + 8, v2);
            }
        }
    }

    // Evalúa Gen 0 reutilizando exactamente la misma Black-Box (BatchView)
    void evaluate_initial_population() {
        const int D = cfg_.dim;
        const int NP = cfg_.np;

        for (int i = 0; i < NP; i += 8) {
            // Empaquetar 8 individuos en child_buffer_ (D * 8)
            for (int d = 0; d < D; ++d) {
                __m256 x = _mm256_load_ps(&population_[d * NP + i]);
                _mm256_store_ps(&child_buffer_[d * 8], x);
            }

            __m256 fit = cost_fn_(BatchView(child_buffer_.data(), D));
            _mm256_store_ps(&fitness_[i], fit);
        }
    }

public:
    explicit DifferentialEvolutionEngine(const DEConfig& config, CostFn cost_fn = CostFn{})
        : cfg_(config),
          cost_fn_(std::move(cost_fn)),
          population_(static_cast<std::size_t>(config.dim) * config.np),
          fitness_(static_cast<std::size_t>(config.np), 0.0f),
          child_buffer_(static_cast<std::size_t>(config.dim) * 8),
          lb_vec_(static_cast<std::size_t>(config.dim) * 8),
          ub_vec_(static_cast<std::size_t>(config.dim) * 8),
          rng_genes_(config.seed),
          rng_jrand_(config.seed ^ 0x9E3779B9u) {
        cfg_.validate();
        prepare_bounds();
    }

    DEResult solve() {
        auto t_start = std::chrono::high_resolution_clock::now();

        const int D = cfg_.dim;
        const int NP = cfg_.np;
        const int np_mask = NP - 1;

        initialize_population();
        evaluate_initial_population();

        const __m256 F_vec  = _mm256_set1_ps(cfg_.F);
        const __m256 CR_vec = _mm256_set1_ps(cfg_.cr);

        for (int g = 0; g < cfg_.generations; ++g) {
            for (int i = 0; i < NP; i += 8) {
                // Selección vectorizada de 3 bloques distintos usando 1 sola llamada AVX2 (8 carriles)
                const int num_blocks = NP / 8;
                const __m256i one_vec = _mm256_set1_epi32(1);
                alignas(32) int lanes[8];

                int offset1 = 0, offset2 = 0, offset3 = 0;
                while (true) {
                    // Genera 8 valores aleatorios en [1, num_blocks - 1] en paralelo
                    __m256i v_rand = _mm256_add_epi32(rng_jrand_.next_bounded(num_blocks - 1), one_vec);
                    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v_rand);

                    int b1 = lanes[0];
                    int k = 1;
                    while (k < 8 && lanes[k] == b1) {
                        ++k;
                    }
                    if (k == 8) continue; // Todos los 8 carriles fueron iguales (casi imposible), regenerar
                    int b2 = lanes[k++];

                    while (k < 8 && (lanes[k] == b1 || lanes[k] == b2)) {
                        ++k;
                    }
                    if (k == 8) continue; // No hubo un 3er valor distinto entre los 8 carriles, regenerar
                    int b3 = lanes[k];

                    offset1 = b1 * 8;
                    offset2 = b2 * 8;
                    offset3 = b3 * 8;
                    break;
                }

                const int idx1 = (i + offset1) & np_mask;
                const int idx2 = (i + offset2) & np_mask;
                const int idx3 = (i + offset3) & np_mask;

                const __m256i jRand = rng_jrand_.next_bounded(D);

                // 1. Mutación + Boundary Policy + Cruce -> depósito en L1 (child_buffer_)
                for (int d = 0; d < D; ++d) {
                    const float* p = &population_[d * NP];

                    __m256 x_i  = _mm256_load_ps(p + i);
                    __m256 x_r1 = _mm256_load_ps(p + idx1);
                    __m256 x_r2 = _mm256_load_ps(p + idx2);
                    __m256 x_r3 = _mm256_load_ps(p + idx3);

                    // Mutación DE/rand/1: v = x_r1 + F * (x_r2 - x_r3)
                    __m256 diff = _mm256_sub_ps(x_r2, x_r3);
                    __m256 v_i  = _mm256_fmadd_ps(F_vec, diff, x_r1);

                    // Aplicación de límites (ClampBounds o UnconstrainedBounds)
                    __m256 lb_d = _mm256_load_ps(&lb_vec_[d * 8]);
                    __m256 ub_d = _mm256_load_ps(&ub_vec_[d * 8]);
                    v_i = BoundsPolicy::apply(v_i, lb_d, ub_d);

                    // Cruce binomial
                    __m256 mask_cr = _mm256_cmp_ps(rng_genes_.next_float(), CR_vec, _CMP_LT_OQ);
                    __m256 mask_j  = _mm256_castsi256_ps(
                        _mm256_cmpeq_epi32(_mm256_set1_epi32(d), jRand)
                    );
                    __m256 mask = _mm256_or_ps(mask_cr, mask_j);

                    __m256 u_d = _mm256_blendv_ps(x_i, v_i, mask);
                    _mm256_store_ps(&child_buffer_[d * 8], u_d);
                }

                // 2. Evaluación Black-Box sobre el lote completo en L1D
                __m256 fitness_children = cost_fn_(BatchView(child_buffer_.data(), D));

                // 3. Selección greedy con Early-Exit
                __m256 fitness_parents = _mm256_load_ps(&fitness_[i]);
                __m256 winners_mask    = _mm256_cmp_ps(fitness_children, fitness_parents, _CMP_LT_OQ);

                if (_mm256_movemask_ps(winners_mask) != 0) {
                    __m256 new_fitness = _mm256_blendv_ps(fitness_parents, fitness_children, winners_mask);
                    _mm256_store_ps(&fitness_[i], new_fitness);

                    for (int d = 0; d < D; ++d) {
                        float* g_ptr = &population_[d * NP];
                        __m256 x_old = _mm256_load_ps(g_ptr + i);
                        __m256 u_d   = _mm256_load_ps(&child_buffer_[d * 8]);
                        __m256 x_new = _mm256_blendv_ps(x_old, u_d, winners_mask);
                        _mm256_store_ps(g_ptr + i, x_new);
                    }
                }
            }
        }

        // Extraer el mejor individuo global
        const float* min_it = std::min_element(fitness_.data(), fitness_.data() + NP);
        const int best_idx  = static_cast<int>(min_it - fitness_.data());

        DEResult result;
        result.best_fitness = *min_it;
        result.best_individual.resize(D);
        for (int d = 0; d < D; ++d) {
            result.best_individual[d] = population_[d * NP + best_idx];
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        result.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        result.total_evaluations = static_cast<uint64_t>(NP) * (static_cast<uint64_t>(cfg_.generations) + 1);

        return result;
    }
};