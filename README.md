# Cache-Conscious Data Structure Design — HPC Optimization Demo

This project accompanies the report *"Cache-Conscious Data Structure Design
for High-Performance Computing"* and demonstrates the **data-locality /
cache-conscious layout** optimization technique identified in Azad, Iqbal,
Hassan, and Roy's empirical study of HPC performance bugs (MSR 2023).

## What this demonstrates

Two independent, head-to-head comparisons of a "pointer-chasing" data
layout versus a "contiguous" data layout:

1. **`data_structures.py`** — `LinkedList` (heap-allocated nodes, analogous
   to `std::forward_list`) vs. `ContiguousArray` (array-backed, analogous
   to `std::vector`). Benchmarked on build time, sequential traversal, and
   linear search.

2. **`particle_layout.py`** — Array-of-Structures (`list[ParticleAoS]`, one
   Python object per particle) vs. Structure-of-Arrays (`ParticlesSoA`,
   one contiguous NumPy array per field). Benchmarked on a vectorizable
   kinetic-energy reduction kernel.

Both comparisons hold the *logical* data and the *computed result*
identical — only the memory layout changes — isolating the effect of data
locality from any algorithmic difference.

## Files

| File | Purpose |
|---|---|
| `data_structures.py` | `LinkedList` and `ContiguousArray` implementations |
| `particle_layout.py` | AoS (`ParticleAoS`) and SoA (`ParticlesSoA`) implementations |
| `benchmark.py` | Runs both benchmarks, writes CSVs and charts to `results/` |
| `tests.py` | Correctness checks (the two layouts must agree on results) |
| `make_screenshots.py` | Renders styled code/terminal screenshots into `results/` |
| `results/` | Generated CSVs, charts (PNG), and screenshots |

## Running it

```bash
pip install numpy matplotlib pygments pillow
python3 tests.py        # correctness checks
python3 benchmark.py    # runs benchmarks, writes results/*.csv and results/*.png
python3 make_screenshots.py   # optional: regenerate documentation screenshots
```

## Summary of results (this machine, Python 3.11, 1,000,000 elements)

| Comparison | Slower (pointer-chasing / AoS) | Faster (contiguous) | Speedup |
|---|---|---|---|
| Sequential traversal | LinkedList: 39.4 ms | ContiguousArray: 33.4 ms | ~1.2x |
| Kinetic-energy kernel | AoS (Python objects): 112.9 ms | SoA (NumPy): 9.7 ms | ~11.6x |

See the full report for discussion of *why* the two demonstrations show
such different speedup magnitudes, and how that compares with the
speedups reported for native C/C++/CUDA HPC code in the source study.

## Source

Azad, M. A. K., Iqbal, N., Hassan, F., & Roy, P. (2023). An empirical
study of high performance computing (HPC) performance bugs. In
*Proceedings of the 20th IEEE/ACM International Conference on Mining
Software Repositories (MSR 2023)*. IEEE.
https://ieeexplore.ieee.org/document/10174003
