# Reproduction guide

[Overview](../README.md) · [Windows walkthrough in French](DEMARRAGE.fr.md) · [Evidence](../reference/README.md)

## Build and record the environment

Run from a source checkout. Keep the Git revision, OS, Python version, compiler, driver and GPU model with each run. The archived Windows environment used CPython 3.12.10. [Constraints](../constraints-py312.txt) pin the principal numerical and testing dependencies. Platform wheels, build dependencies, transitive libraries and the OS can differ.

For the wheel-building helper use the commands in the [README](../README.md). A manual install into an active 64-bit CPython 3.12 environment is also supported.

```bash
python -m pip install -c constraints-py312.txt ".[bench,test]"
python -m pip check
python -m better_dupire doctor --device cpu
python -m pytest -q
python examples/price.py
```

For CUDA, install `".[bench,test,cuda]"` and run `python -m better_dupire doctor --device cuda --gpu-id 0`. The GPU path uses the NVIDIA driver API and NVRTC. The native shared library and kernel sources are in the wheel. The complete evidence, scripts and large experiments live in the checkout. Rebuild after changing library sources. The runner checks the installed sources against the checkout.

## Reproduction levels

| Level | Command from an active environment | Reference dependence |
|---|---|---|
| Audit | `python reproduce.py verify --out runs/audit` | Reprice saved laws, verify score rows, intervals and calendar diagnostics. The output directory must be new. |
| Paired fit | `python reproduce.py paired --device cpu --workers 6 --out runs/paired` | Use the checked-in first Windows pass for V2 selection and common inputs. Refit the paired models and audit against saved comparator quotes. |
| Research run | `python reproduce.py full --device cpu --workers 6 --out runs/full` | Estimate from the distributed data. Reference price tables are used in the final reconciliation. |

The launcher sets Python's hash seed and restricts BLAS and OpenMP pools to one thread in child processes. The worker count controls parallel jobs. GPU jobs retain CPU work, including statistical fits, optimization and host orchestration. The CPU and GPU modes share the data and masks.

The first stage of `full` runs the original four-stage benchmark once. The next stage uses the resulting selection, the observed-pair routes, and a PDE scale of 4. Then eSSVI and SANOS are fit from visible quotes. The final stage recomputes diagnostics and compares local fits with the archived reference. In the timing benchmark alone a wider set of diagnostic routes is preserved. The final observed-pair study excludes synthetic legs.

## Progress and resumption

```bash
python reproduce.py status --out runs/full --watch
python reproduce.py full --device cpu --workers 6 --out runs/full --resume
```

Use the status command in a second shell. Only resume after the original process has stopped. Completed stages are sealed with SHA-256. The launcher refuses to reuse a directory for a different specification. Interrupted benchmark passes and paired jobs have their own checkpoints. Short incomplete comparator or audit phases are renamed and restarted. Preserve all output files until completion.

## Auditing a run

- `progress.json` contains the environment, input and code fingerprints and current phase.
- `bench/<pass>/v2/` contains the GP ablation, solver reports, model selection, convexity checks, scores and uncertainty tables.
- `paired/prix.csv.gz` contains the contract results. `paired/carnets.csv` and `paired/paires.csv` record the routing and observed legs. `paired/bilan.json` reports strict, same-day and extended coverage. A successful coverage check can coexist with `strict_complete=false`.
- `comparators/validation_sanos.csv` records the candidates scored before the test, and `comparators/etude/monthly.csv.gz` records the held-out prices.
- `audit/comparison.json` reports separately whether the core checks passed and whether every compared series passed. `audit/price_drift.csv` lists the maximum absolute differences and affected rows and books by scope. The absolute price tolerance is **0.00001 index point**. The core includes chronological V2, the common-pair Dupire fit and the strict regime fit. Broader regime-route differences and comparator drift remain visible. Never substitute saved fits for the local estimates.
- `audit/bilan.csv` and `audit/paires.csv` concern the normalized calendar checks. The decimal audit re-evaluates the inequalities using 42-digit working precision on the supplied prices. It cannot recover information lost to earlier floating-point rounding.

Use the [archived interval table](../reference/windows/paired/intervalles.csv) to check the graph with `python scripts/plot_matched.py --check`. To regenerate it use the same command without `--check`.

## Timing

```bash
python research/benchmark/bench_cli.py bench --devices both --gpu-id 0 --workers 8 --repeat 3 --out runs/timing
python research/benchmark/bench_cli.py status --out runs/timing --watch
python research/benchmark/bench_cli.py verify --out runs/timing
```

Run the middle command in a separate terminal while the benchmark is active. The first command alternates the device order by pair. Report the median of the per-pair ratios of wall times and the raw times, not the ratio of separate medians. Keep worker count, power settings and background load consistent. The recorded times include the native study, curve export, V2 and the first regime comparison. Installation, the extended paired study, independent eSSVI/SANOS fitting and final cross-platform checks are outside this timing scope. The [archived timings](../reference/windows/timing/) are observations on one system. A kernel microbenchmark does not measure the study.

## Troubleshooting

| Symptom | Action |
|---|---|
| Missing native shared library or a source mismatch | Rebuild with `build_install.py` and invoke the Python inside the resulting environment. |
| CUDA initialization or NVRTC error | Check the selected GPU, driver and CUDA extra using `doctor`. Use an explicitly selected CPU run in a fresh directory if needed. |
| Unknown QuantLib import | Install the `bench` extra. The small pricing wheel alone omits research dependencies. |
| Existing output or resume mismatch | Choose a new destination. Preserve the previous run for comparison. |
| A local optimizer reaches a different solution | Compare `audit/price_drift.csv`, routes, solver counters and selected settings before interpreting the aggregate RMSE. |
