# Reference evidence

[Back to the project](../README.md) · [How to reproduce](../docs/REPRODUCIBILITY.md)

The checked-in snapshot is the evidence needed to replay the study and check the claims. The rawest distributed inputs are the [filtered market files](../src/better_dupire/data) with their own [manifest](../src/better_dupire/data/manifest.json). They are independent of this results directory.

| Location | Origin and intended use |
|---|---|
| [windows/01cu-1](windows/01cu-1) | Selected outputs of the first Windows GPU benchmark pass, including the upstream manifest and the price tables required by the paired run. |
| [windows/01cu-1/v2](windows/01cu-1/v2) | Original V2 scores, block intervals, history ablation, discrete convexity audit, selection and SVI diagnostics. |
| [windows/paired](windows/paired) | Windows extended comparison. The quote-level ledger, pairs, routes, replays, rejected cases, elapsed time, uncertainty and summary scores are retained. |
| [windows/timing](windows/timing) | Three alternating CPU/CUDA pairs. Machine-specific identifiers have been omitted from the environment extract. |
| [comparators/etude](comparators/etude) | Selected contract and price columns from the independent eSSVI and SANOS study. These comparator estimates have separate provenance from the Windows V2 fit. |

The authoritative inventory for this checkout is [SHA256SUMS](SHA256SUMS). Original run manifests preserve the identity of the upstream computations. Some upstream intermediate files are intentionally omitted. This snapshot has no executable binaries or saved optimizer caches. The compressed CSV files are ordinary Git blobs.

For each monthly observation the join key is `(case, date, days, k, cp)`. Columns `bid` and `ask` determine the target midpoint. `f` is the forward and `d` is the discount factor. In [the paired ledger](windows/paired/prix.csv.gz), `Dupire_b3` denotes chronological V2, `Dupire_commun` the common-pair refit, and `Regime_recalibre` the regime refit. Use `route` to distinguish the initial mask from coverage extensions.

To audit this snapshot run `python reproduce.py verify`. To regenerate the figure from the interval table run `python scripts/plot_matched.py`. Do not overwrite reference fits with new output. Use a new run directory and inspect the price-level drift report.
