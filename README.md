# AVX2 Differential Evolution Engine

A C++17 implementation of Differential Evolution (`DE/rand/1/bin`) written from scratch using AVX2 intrinsics. 

I built this project to learn low-level SIMD vectorization and see how far I could push the performance of an evolutionary algorithm on my own hardware (an Intel Broadwell CPU). Right now, it includes a few classic benchmark functions (`Sphere`, `SumOfSquares`, and `Rosenbrock`) to test different memory and compute patterns.

## Key Implementation Details

* **SoA Layout & 32-Byte Alignment:** The population is stored as a contiguous Structure of Arrays (`[D * NP]`) using a custom aligned allocator (`AlignedBuffer`) to support aligned vector loads and stores (`_mm256_load_ps`).
* **Gather-Free Parent Selection:** Instead of picking individual random parents and paying the penalty of scalar gather instructions, parent selection operates on contiguous, aligned blocks of 8 individuals.
* **L1D Working Buffer:** Offspring are generated and evaluated in small batches of 8 (`child_buffer_` / `BatchView`) so the active data stays inside the L1 data cache.
* **Vectorized PRNG:** Uses a custom 8-lane AVX2 Xorshift generator (`XorshiftAVX2`) with Lemire's bounded integer reduction to avoid scalar random number bottlenecks.

## Benchmarks

Tested on a single core of an Intel Broadwell laptop CPU:

| Function | Dimensions | Population | Generations | Time |
| :--- | :---: | :---: | :---: | :---: |
| **Sphere** | 128 | 256 | 20,000 | 741.81 ms |
| **Rosenbrock** | 50 | 1,024 | 15,000 | 1153.48 ms |
| **Sum of Squares** | 50 | 1,024 | 15,000 | 956.17 ms |

## Build & Run

Requires a C++17 compiler and a CPU with AVX2 and FMA support. Using `-ffast-math` is recommended to avoid denormal float penalties when solutions converge close to zero.

```bash
g++ -std=c++17 -O3 -march=native -ffast-math DE.cpp -o DE
./DE
