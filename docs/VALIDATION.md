# Validation record

The published numbers in the [overview](../README.md) use the archived Windows study and the independently fitted eSSVI and SANOS estimates. This check records a second computation on Linux. It documents platform sensitivity so a reader can distinguish an implementation problem from a numerically different optimum.

## Environment and checks

- Linux x86-64, CPython 3.12.16, GCC 14.2.0, the [pinned numerical packages](../constraints-py312.txt), C++17 CPU backend. The Windows reference records CPython 3.12.10 and an NVIDIA GeForce RTX 3090. No new GPU timing was measured on Linux.
- A clean local Git clone with a space in its path built a new wheel in a new virtual environment. The dependencies came from a local wheel cache. Both Python examples ran. The suite passed 58 tests. The CPU reference audit also passed, including the 42-digit calendar calculation and 36 paired intervals.
- The regenerated study used the individual benchmark, paired, comparator and audit commands with seven workers. The benchmark verified 70,974 monthly targets, 1,120 paper targets and 878 later targets. Recomputing a selected fit from its stored parameters and recalibrating it from the original quotes are different tests.

## Price reconstruction

| Protocol | Model | Linux CPU RMSE | Windows RMSE |
|---|---|---:|---:|
| Distributed | GP–Dupire V2 | 9.633704 | 9.633704 |
| Sparse | GP–Dupire V2 | 22.517327 | 22.517327 |
| Distributed | Raw GP | 9.658133 | 9.658133 |
| Sparse | Raw GP | 26.743418 | 26.743418 |
| Sparse | SVI | 198.835418 | 199.111267 |
| Sparse | Multistart SVI | 237.276773 | 237.276593 |
| Sparse | Regularized SVI | 29.164544 | 29.164544 |

For the same 1,319 fits, the original SVI solver reached its budget 347 times on Linux and 350 times on Windows. The multistart routine returned a solution without a final iteration limit in both environments. The raw sparse estimates show why convergence and accuracy must be reported separately.

## Extended comparison and numerical drift

The fresh seven-worker calculation reproduced the routing for all 1,312 books, with 833 strict books, 1,292 same-day books and 20 requiring an earlier calibration. The original masks and carry are retained in the strict scope. Repricing the new regime estimates from their own saved parameters had a maximum absolute difference of zero.

Against the archived Windows prices, the tolerance is 0.00001 index point. The maximum absolute differences were below 3.23 × 10⁻⁹ for chronological V2, 9.90 × 10⁻¹⁰ for common-pair Dupire and 5.16 × 10⁻⁸ for strict regime fits. Independently refitting eSSVI, SANOS and the SANOS box variant produced zero price differences from the separate comparator reference.

Two non-strict books exceeded the tolerance for the regime refit. Both used the `visible` route with the same routing decision on each platform.

| Mask | Date | Days to expiry | Prices outside tolerance | Largest absolute difference |
|---|---|---:|---:|---:|
| Distributed | 2026-05-28 | 83 | 52 | 2.3070 |
| Sparse | 2026-09-07 | 44 | 82 | 66.5487 |

Over the full scope the recalculated regime RMSE is 80.188816 in distributed and 111.301680 in sparse, compared with 80.188764 and 111.334921 in the archived run. The corresponding common-pair Dupire RMSEs remain 21.944242 and 35.924270. The test therefore reports `core_within_tolerance=true` and `all_prices_within_tolerance=false`.

[Per-series diagnostic table](linux-price-drift.csv) · [Comparison code](../research/audit/compare.py) · [Reproduction commands](REPRODUCIBILITY.md)

Differences are reported as observed. The logs do not isolate a hardware, operating-system or solver cause. A within-run consistency check alone cannot establish cross-platform identity.
