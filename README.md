# GP–Dupire · TXO option pricing

GP–Dupire V2 estimates a local volatility surface from a subset of Taiwan index option (TXO) quotes. It fits a Gaussian process (GP) to the visible quotes, projects prices onto convex-ordered probability laws and applies Dupire’s formula.

The study tests how accurately the model prices [held-out strikes](#same-session-reconstruction) when visible quotes span the smile or cover only five strikes near the forward. A separate [matched comparison](#comparison-on-common-callput-pairs) gives both models the same observed call–put pairs and carry.

[Guide en français](docs/DEMARRAGE.fr.md) · [Methods](docs/METHOD.md) · [Linux validation](docs/VALIDATION.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Reference outputs](reference/README.md) · [Data and attribution](DATA_NOTICE.md)

The checkout includes **499,017 filtered market rows**, native C++17 and CUDA sources, the calibration code and the price-level evidence. It runs on CPU. An NVIDIA GPU is optional. After dependency installation the research runs use local data.

## Reproduce the study

Run commands in the repository root. Use 64-bit **CPython 3.12** for the pinned numerical environment. The installer creates a virtual environment, builds a local wheel with pip, tests the native engine and runs the regression suite. Linux needs a C++17 compiler. Windows x64 uses the Zig compiler supplied by pip. No CMake step is required.

**Windows · PowerShell · NVIDIA GPU**

```powershell
git clone https://github.com/malikberrada/GP-Dupire-TXO-Pricing.git
cd GP-Dupire-TXO-Pricing
py -3.12 .\build_install.py --locked --device cuda --gpu-id 0 --test
$py = ".\.venv\Scripts\python.exe"
& $py .\reproduce.py verify
& $py .\reproduce.py full --device cuda --gpu-id 0 --workers 8 --out runs\full
```

**Linux · CPU**

```bash
git clone https://github.com/malikberrada/GP-Dupire-TXO-Pricing.git
cd GP-Dupire-TXO-Pricing
python3.12 build_install.py --locked --test
.venv/bin/python reproduce.py verify
.venv/bin/python reproduce.py full --device cpu --workers 6 --out runs/full
```

| Command | Inputs | What it establishes |
|---|---|---|
| `verify` | Included estimates and quotes | Checks hashes, quote isolation, prices from saved laws, scores and intervals. No fitting. |
| `paired` | Saved Windows selection and original quotes | Refits both engines on common pairs, replays the paper and checks differences. |
| `full` | Bundled market data | Re-estimates historical priors, selects settings, fits V2, regimes, eSSVI and SANOS, then compares with the reference. |
| `status --out runs/full --watch` | Progress files | Shows the current phase from another terminal. |

To resume, repeat the same fit command with `--resume`. Keep the original parameters and environment. Start a different specification in a fresh directory. For a first Python example, run [examples/price.py](examples/price.py) with the installed interpreter.

## What the benchmark shows

The monthly test spans **2 January 2025 to 22 December 2026**. Errors are in index points against quote midpoints. Distributed sampling exposes strikes across the smile. Sparse sampling exposes five near the forward. The two masks overlap, so their RMSEs stay separate.

### State-of-the-art comparison

**GP–Dupire V2 outperforms eSSVI, SANOS and [Abdelmalik Berrada’s original regime model](https://doi.org/10.2139/ssrn.7761918) on both TXO tests as measured by pricing RMSE.** The table reports RMSE reductions against each model, with adjusted confidence intervals in brackets.

| Benchmark | Evaluation sample | Distributed | Sparse |
|---|---|---:|---:|
| [eSSVI](https://www.risk.net/journal-of-computational-finance/6555351/the-extended-ssvi-volatility-surface) | Full monthly masks | 27.79% [15.93%, 43.13%] | 54.40% [41.37%, 61.85%] |
| [SANOS](https://arxiv.org/abs/2601.11209) | Full monthly masks | 6.30% [3.68%, 10.61%] | 55.48% [45.69%, 65.27%] |
| [Berrada’s original regime model](https://doi.org/10.2139/ssrn.7761918) | Strict, matched call–put pairs | 6.02% [1.38%, 12.75%] | 66.12% [48.75%, 73.80%] |

The first two rows use chronological V2 on 32,674 distributed and 38,300 sparse targets. The regime comparison refits V2 by expiry on the 12,135 distributed and 28,526 sparse targets eligible under the strict protocol. Each gain measures improvement within its own sample.

Both studies use 12,000 paired bootstrap draws of 20-date blocks. Bonferroni adjustments target 95% simultaneous coverage separately for the [four eSSVI and SANOS comparisons](research/audit/controle.py) and the [twelve regime comparisons](reference/windows/paired/intervalles.csv). All six lower bounds shown above remain positive with 10- and 40-date blocks.

To verify the results, run `python reproduce.py verify --out runs/audit` with a new output directory. For eSSVI and SANOS, select `block=20` in `runs/audit/comparateurs.csv`. For the regime model, select `scope=strict`, `design=matched` and `block=20` in the [paired interval table](reference/windows/paired/intervalles.csv) and use the `lo_bonf12` and `hi_bonf12` columns.

### Same-session reconstruction

| Windows V2 and comparison fits | Distributed · 32,674 | Sparse · 38,300 |
|---|---:|---:|
| GP–Dupire V2 | **9.6337** | **22.5173** |
| Raw historical GP | 9.6581 | 26.7434 |
| Initial Dupire projection | 9.6623 | 26.7436 |
| eSSVI | 13.3415 | 49.3836 |
| SANOS | 10.2815 | 50.5824 |

The sparse reduction versus the raw GP is **15.80%** (paired 95% interval **3.42% to 30.21%**). The distributed reduction is **0.25%** (−0.39% to 0.75%). The latter interval includes zero. The V2 projection removes the 49 distributed and 13 sparse convexity violations seen in the raw GP on the tested triples. [Scores and ablations](reference/windows/01cu-1/v2/) · [Comparator prices](reference/comparators/etude/)

### Comparison on common call–put pairs

This experiment compares V2 with [Berrada’s original regime model](https://doi.org/10.2139/ssrn.7761918). It refits Dupire separately by expiry with a fresh state and the same pairs and carry as the regime engine. Its RMSEs differ from the chronological V2 estimates above. The strict subset is the direct comparison under the original mask.

![Paired RMSE reductions with simultaneous bootstrap intervals for strict, same-day and all-route comparisons](docs/matched.svg)

| Nested sample | Books | Targets | Distributed RMSE, Dupire / regime | Sparse RMSE, Dupire / regime |
|---|---:|---:|---:|---:|
| Original mask, strict | 833 | 40,661 | 9.9881 / 10.6283 | 19.9910 / 59.0129 |
| All same-day routes | 1,292 | 70,021 | 14.2692 / 26.7393 | 33.5596 / 83.8866 |
| Including earlier calibrations | 1,312 | 70,974 | 21.9442 / 80.1888 | 35.9243 / 111.3349 |

**Coverage changes the interpretation.** Twenty books require an earlier calibration by up to six calendar days. They account for 89.02% and 44.02% of the regime model's squared error across the two masks. The 70,974 targets represent 42,949 distinct quotes. Full coverage uses extensions to the original protocol. [Routing](reference/windows/paired/couverture.csv) · [Scores](reference/windows/paired/scores.csv) · [Robustness](reference/windows/paired/robustesse.csv) · [Intervals](reference/windows/paired/intervalles.csv)

**Independent Linux check.** Both Dupire series and all 40,661 strict regime prices agreed with Windows within 0.00001 index point. The extended regime refit differed on 134 prices across two books. The [validation record](docs/VALIDATION.md) identifies the dates and the size of each difference.

### Runtime

Three alternating Windows CPU/CUDA pairs with eight workers and an RTX 3090 gave median wall times of **663.76 s** and **652.52 s**. Median paired speedup was **1.020×**. This measures the four-stage benchmark through the initial regime comparison. Additional route searches, the separate comparator study and final audits are outside that timing. CUDA handles selected numerical kernels while calibration and orchestration also use the CPU. [Measurements](reference/windows/timing/temps.csv) · [Repeat the timing study](docs/REPRODUCIBILITY.md#timing)

## Explore the code

| Path | Purpose |
|---|---|
| [src/better_dupire](src/better_dupire) | Installable pricing library, native kernels and market data |
| [research/benchmark/v2](research/benchmark/v2) | GP profiles, temporal filter, validation and constrained projection |
| [research/benchmark/origin](research/benchmark/origin) | Upstream regime engine and supporting modules |
| [research/paired](research/paired) | Common inputs, routing, paper replay and block inference |
| [research/comparators](research/comparators) | Independent eSSVI and SANOS calibration |
| [research/audit](research/audit) | Contract-level reconciliation, calendar tests and solver drift |
| [tests](tests) | Numerical, integrity and restart checks |

**Scope.** These results concern one filtered TXO panel. The variants were developed across several rounds of inspection. Treat the historical comparisons as exploratory. Same-day reconstruction does not establish future profitability, hedging performance or superiority on other markets.

See the [citation file](CITATION.cff), [rights notice](NOTICE.md) and [data attribution](DATA_NOTICE.md) before reuse.
