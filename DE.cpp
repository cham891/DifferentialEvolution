#include <iomanip>
#include <iostream>
#include <string>
#include "DEEngine.hpp"
#include "Policies.hpp"

void print_benchmark(const std::string& name, const DEResult& res) {
    double mfeps = (res.total_evaluations / (res.elapsed_ms / 1000.0)) / 1e6;
    std::cout << "=== " << name << " ===\n"
              << "  Tiempo       : " << std::fixed << std::setprecision(2) << res.elapsed_ms << " ms\n"
              << "  Throughput   : " << std::fixed << std::setprecision(2) << mfeps << " MFEPS\n"
              << "  Best Fitness : " << std::scientific << std::setprecision(6) << res.best_fitness << "\n"
              << "  Best X[0..2] : [";
    for (std::size_t d = 0; d < std::min<std::size_t>(3, res.best_individual.size()); ++d) {
        std::cout << std::fixed << std::setprecision(4) << res.best_individual[d]
                  << (d + 1 < std::min<std::size_t>(3, res.best_individual.size()) ? ", " : "");
    }
    std::cout << "]\n\n";
}

int main() {
    {
        DEConfig cfg;
        cfg.generations = 20000;
        cfg.np = 256;
        cfg.dim = 128;
        cfg.F = 0.5f;
        cfg.cr = 0.8f;
        cfg.lb = std::vector<float>(cfg.dim, -5.12f);
        cfg.ub = std::vector<float>(cfg.dim,  5.12f);

        DifferentialEvolutionEngine<Sphere, ClampBounds> engine(cfg);
        DEResult res = engine.solve();
        std::string title = "Sphere (D=";
        title += std::to_string(cfg.dim);
        title += ", NP=";
        title += std::to_string(cfg.np);
        title += ", g=";
        title += std::to_string(cfg.generations);
        title += ")";
        print_benchmark(title, res);
    }

    {
        DEConfig cfg;
        cfg.generations = 15000;
        cfg.np = 1024;
        cfg.dim = 50;
        cfg.F = 0.5f;
        cfg.cr = 0.8f;
        cfg.lb = std::vector<float>(cfg.dim, -5.0f);
        cfg.ub = std::vector<float>(cfg.dim,  10.0f);

        DifferentialEvolutionEngine<Rosenbrock, ClampBounds> engine(cfg);
        DEResult res = engine.solve();
        std::string title = "Rosenbrock (D=";
        title += std::to_string(cfg.dim);
        title += ", NP=";
        title += std::to_string(cfg.np);
        title += ", g=";
        title += std::to_string(cfg.generations);
        title += ")";
        print_benchmark(title, res);
    }

    {
        DEConfig cfg;
        cfg.generations = 15000;
        cfg.np = 1024;
        cfg.dim = 50;
        cfg.F = 0.5f;
        cfg.cr = 0.8f;
        cfg.lb = std::vector<float>(cfg.dim, -5.0f);
        cfg.ub = std::vector<float>(cfg.dim,  10.0f);

        DifferentialEvolutionEngine<SumOfSquares, ClampBounds> engine(cfg);
        DEResult res = engine.solve();
        std::string title = "Rosenbrock (D=";
        title += std::to_string(cfg.dim);
        title += ", NP=";
        title += std::to_string(cfg.np);
        title += ", g=";
        title += std::to_string(cfg.generations);
        title += ")";
        print_benchmark(title, res);
    }

    return 0;
}