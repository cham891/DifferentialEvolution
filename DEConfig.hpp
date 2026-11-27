#pragma once

#include <immintrin.h>
#include <cstdint>
#include <stdexcept>
#include <vector>

// ============================================================================
// 1. CONFIGURACIÓN DEL MOTOR (Contrato de entrada con validación)
// ============================================================================
struct DEConfig {
    int generations = 5000;
    int np = 2048;
    int dim = 2;
    float F = 0.5f;
    float cr = 0.8f;
    uint32_t seed = 42;
    std::vector<float> lb;
    std::vector<float> ub;

    // Valida que los parámetros cumplan las restricciones físicas del motor SIMD
    void validate() const {
        if (generations <= 0) {
            throw std::invalid_argument("generations debe ser mayor que 0.");
        }
        // Verifica potencia de 2 usando bit-trick: (np & (np - 1)) == 0
        if (np < 32 || (np & (np - 1)) != 0) {
            throw std::invalid_argument("np debe ser potencia de 2 y >= 32 (ej. 32, 64, 256, 2048).");
        }
        if (dim <= 0) {
            throw std::invalid_argument("dim debe ser mayor que 0.");
        }
        if (static_cast<int>(lb.size()) != dim || static_cast<int>(ub.size()) != dim) {
            throw std::invalid_argument("lb y ub deben tener exactamente 'dim' elementos.");
        }
        for (int d = 0; d < dim; ++d) {
            if (lb[d] > ub[d]) {
                throw std::invalid_argument("lb[d] no puede ser mayor que ub[d].");
            }
        }
    }
};

// ============================================================================
// 2. RESULTADO DE LA OPTIMIZACIÓN (Contrato de salida)
// ============================================================================
struct DEResult {
    std::vector<float> best_individual;
    float best_fitness = 0.0f;
    double elapsed_ms = 0.0;
    uint64_t total_evaluations = 0;
};

// ============================================================================
// 3. VISTA DEL LOTE PARA LA BLACK-BOX (Zero-overhead sobre L1D)
// ============================================================================
class BatchView {
private:
    const float* data_; // Apunta al child_buffer alineado a 32 bytes (D * 8 floats)
    int dim_;

public:
    constexpr BatchView(const float* aligned_data, int dim) noexcept
        : data_(aligned_data), dim_(dim) {}

    // Entrega los 8 valores de la dimensión 'd' directamente en un registro YMM
    inline __m256 dim(int d) const noexcept {
        return _mm256_load_ps(data_ + d * 8);
    }

    inline int dimensions() const noexcept {
        return dim_;
    }
};