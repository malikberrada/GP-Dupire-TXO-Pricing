# Method and interpretation

[Overview](../README.md) · [Reproduction](REPRODUCIBILITY.md) · [Mathematical details in French](STATIC_ARBITRAGE.fr.md)

## Research question

Given a small visible subset of a same-session smile, how well can one price the remaining contracts while controlling the shape of the call surface? The target is the midpoint of a filtered European option quote in index points. The sample is conditional on upstream price, liquidity and maturity filters. Quotes need not be synchronous. The exercise does not measure tradable returns.

## From quotes to local volatility

1. **Separate the observations.** [The split](../src/better_dupire/market.py) retains every fourth sorted observation and the last one for the distributed design. Sparse sampling uses the strikes nearest 98%, 99%, 100%, 101% and 102% of the forward, with duplicates removed. A book needs at least five distinct retained indices and at least one held-out target.
2. **Predict the smile.** Start with historical smile moments from 2018–2022. Use visible Black implied total standard deviations. With an at-the-money scale $s_0$, the response is $\log(s/s_0)$ at $z=\log(K/F)/s_0$. V2 combines static GP specifications with a two-factor time filter. The filter uses the observations available by the valuation date. No held-out midpoint is a fitting response on that date.
3. **Select and freeze.** Estimate initial blend weights on 2023, validate the blend penalty and projection on 2024, then refit the weights on 2023–2024. Weights are nonnegative and sum to one. Profiles combine in price space. The monthly evaluation starts in 2025. See the [selection settings](../reference/windows/01cu-1/v2/selection.json) and [V2 protocol](V2.fr.md) for the variants considered across iterations.
4. **Project.** Fit a finite positive-support distribution at each expiry by constrained least squares in price space. For atom locations $a_i$ and weights $p_i$, require $p_i\ge 0$, $\sum_i p_i=1$ and $\sum_i p_i a_i=1$. Enforce increasing convex order across expiries through call inequalities at support knots. Between consecutive knots the unsmoothed call functions are affine, so the constraints extend to intervening strikes.
5. **Smooth and interpolate.** Apply mean-one lognormal smoothing with nondecreasing variance. For a call $C(T,K)$ write $x=K/F_T$ and $c(T,x)=C(T,K)/(D_T F_T)$. Under deterministic proportional carry, the local variance in these coordinates is

$$
\sigma_{\mathrm{loc}}^2(T,x)=\frac{2\,\partial_T c(T,x)}{x^2\,\partial_{xx} c(T,x)}.
$$

The numerator is evaluated at constant forward moneyness. Calendar order and positive density give the required sign where the derivatives exist. At maturity knots one needs a side convention. The [proof](STATIC_ARBITRAGE.fr.md) specifies the interpolation, assumptions and conditional stability result. A theorem for the represented surface does not identify a unique market dynamics, guarantee an exact fit within every quote or bound extrapolation errors.

## What is specific to this study

| Established work | Role here |
|---|---|
| [Chataigner, Cousin, Crépey, Dixon and Gueye](https://arxiv.org/abs/2212.09957) study learning local volatility with shape constraints, including GP methods. | Here the GP estimates a normalized smile. A separate finite-law projection constrains prices after the GP and the causal blend. |
| [Brigo, Mercurio and Rapisarda](https://www.ma.imperial.ac.uk/~dbrigo/lognsmile.pdf) develop lognormal-mixture dynamics. | The lognormal components smooth a discrete law with unit mean. A mixture representation is prior art. |
| [Buehler et al., SANOS](https://arxiv.org/abs/2601.11209) give a direct precedent for smoothed discrete laws and interpolation. | The study combines a historical GP price target with constrained projection and measures the contribution of each step on the same masks. The independent SANOS comparator implements the v4 section 4.2 MDL specification with zero omega. |
| [Berrada, SSRN 7761918](https://doi.org/10.2139/ssrn.7761918) studies bounds, wing information and conditional dynamics. | The repository reuses the original regime engine and adds a documented common-pair experiment, routes for incomplete books, error breakdowns and a replay of the original masks and episodes. |

The contribution evaluated here is the combination of a historical GP, a causal blend, a constrained projection and tests that separate the effect of information from the effect of projection. The no-history ablation holds the original settings fixed. Its RMSE changes from 10.4911 to 9.6623 for distributed quotes and from 87.7155 to 26.7436 for sparse quotes when history is restored. Those are initial-model values. [Ablation table](../reference/windows/01cu-1/v2/ablation.csv)

## Comparing to a regime price

The [original terminal engine](../research/benchmark/origin/terminal.py) is preserved with SHA-256 `80cc148f51d04a54790995de5a77031097732b16e2bbeb1ecbfb009e2459ff3a`. Both legs of each target strike are excluded from the fit. If the strict design is infeasible, the research code can select complete visible pairs, a feasible subset, additional observed strikes or an earlier calibration. The 20 earlier books include one split across two grids. No missing leg is manufactured in the final paired comparison.

- **Matched** refits Dupire per expiry from a fresh state and the same quotes, date and carry as the regime engine. Historical settings are retained. Priors differ. When dates differ the regime filter observes the futures path while the Dupire PDE uses the current forward.
- **Fixed** retains chronological V2 and the 67,759 existing observed-pair regime prices, completing the remaining targets with the documented routes.
- **Refit** retains chronological V2 and recalibrates the regime model for the entire panel.

Report strict, same-day and extended scopes separately. The design and scope are independent choices. The separate seven-mask replay (1,120 targets) and two later episodes (878 targets) do not contribute to the monthly scores. See [paired experiment](PAIRED.fr.md).

## Reading the evidence

RMSE weights target quotes equally within a protocol. A positive gain is $100(1-\mathrm{RMSE}_{D}/\mathrm{RMSE}_{R})$. Circular bootstrap draws resample eligible dates in blocks, keeping maturities and strikes together. The precomputed sensitivity tables use 12,000 draws for each block length of 10, 20 and 40 dates, seed 7761918. The README graph selects 20 and uses the Bonferroni columns for twelve contrasts. Repeated development on this panel limits confirmatory interpretation.

The independent calendar audit checks normalized call inequalities on observed grids. It finds zero necessary-condition violations for chronological V2 over 468 adjacent maturity pairs. On the common-pair inputs, 467 pairs are comparable, with zero flagged for Dupire and 23 for the regime estimates. These are model diagnostics under specified carry assumptions. A finite check cannot prove a continuum statement or establish an executable arbitrage.

Better numerical convergence is a separate question from extrapolation. On the archived Windows run, multistart SVI recovered all 350 previous iteration limits, yet sparse RMSE went from 199.1113 to 237.2766. The separately validated regularized objective reached 29.1645. Bound hits remain possible. [Solver counters](../reference/windows/01cu-1/v2/solvers.json) · [Detailed scores](../reference/windows/01cu-1/v2/scores.csv)
