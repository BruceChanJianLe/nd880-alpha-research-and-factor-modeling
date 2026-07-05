A research notebook that builds a **multi-factor equity model** end to end on
end-of-day data: it estimates a statistical (PCA) risk model, engineers a set of
alpha factors, evaluates them with Alphalens, and then solves a convex optimization
that maximizes expected alpha while holding portfolio risk, factor exposures, and
position sizes within limits. Pricing is pulled through a **Zipline** pipeline on the
end-of-day Quotemedia bundle.

> Conclusion:
> I learned how to build a statistical risk model with PCA, decomposing returns into
> factor betas, a factor-covariance matrix, and idiosyncratic variance, and how to
> engineer and stress-test alpha factors (momentum, sector-neutral mean reversion,
> overnight sentiment) with Alphalens rather than trusting raw returns. Finally I saw
> how to fold the alpha and the risk model into a single convex optimization, and how
> risk caps, factor-exposure bounds, and regularization change the resulting holdings.

## What it does

**Data & universe**
1. **Pipeline engine**:  
Load the Quotemedia end-of-day bundle (491 equities) and build a Zipline `SimplePipelineEngine`
over a **liquidity-screened universe**. The most-liquid names by 120-day average dollar volume
(`AverageDollarVolume(window_length=120).top(500)`; the bundle's 491 stocks all clear the 500-name cap).  
1. **Returns**:  
Pull daily close history through the `DataPortal` and convert to a returns matrix (`get_pricing`).  

**Statistical risk model (PCA)**

A **statistical** factor model (factors are PCA-derived, not fundamental) that decomposes the
asset return covariance into common-factor and specific components:

$$\Sigma = B\,F\,B^{\top} + S$$

where `B` is the matrix of factor betas, `F` the factor-covariance matrix, and `S` the diagonal
of idiosyncratic (specific) variances.

1. **Fit PCA**:  
Decompose ~5 years of returns into a handful of statistical factors (`fit_pca`).  
1. **Factor betas & returns**:  
Extract each stock's exposure to the factors (`B`) and the factor return series (`factor_betas`, `factor_returns`).  
1. **Risk decomposition**:  
Build the annualized **factor-covariance matrix** `F`, the **idiosyncratic variance** matrix/vector `S`, and a function that predicts a portfolio's risk $x^{\top}\Sigma x$ from them (`factor_cov_matrix`, `idiosyncratic_var_matrix`, `idiosyncratic_var_vector`, `predict_portfolio_risk`).  

The first component behaves like a market factor (≈39% of variance); the 20 statistical factors together capture ≈59%, leaving the rest as stock-specific risk in `S`.

![PCA variance explained](images/pca_explained_variance.png)

**Alpha factors**
1. **Momentum**: 1-year trailing return (`momentum_1yr`).
1. **Mean reversion**: 5-day return, **sector-neutralized** by de-meaning within sector, plus a moving-average-smoothed variant (`mean_reversion_5day_sector_neutral`, `..._smoothed`).
1. **Overnight sentiment**: close-to-open returns accumulated over a trailing window, plus a smoothed variant (`CTO`, `TrailingOvernightReturns`, `overnight_sentiment`, `..._smoothed`).
1. **Combine**: run all factors through one pipeline.

**Factor evaluation (Alphalens)**
1. **Quantile analysis**: factor returns and **basis-points-per-day** by quantile.
1. **Turnover analysis**: factor-rank autocorrelation / turnover, to gauge trading cost.
1. **Sharpe ratio**: annualized Sharpe of each factor's returns (`sharpe_ratio`).

**Risk-constrained portfolio optimization (cvxpy)**

A constrained **mean-variance** program, maximizes expected alpha subject to a variance budget,
factor-exposure limits, dollar-neutrality, and leverage/position bounds:

$$\max_{x}\; \alpha^{\top}x$$

_subject to_

- $x^{\top}\Sigma x \le \text{risk\_cap}^{2}$  
  _Maximize the objective (e.g., expected return) without taking more than the allowed amount of risk._  
  _Portfolio **variance budget**, with $\Sigma = BFB^{\top}+S$_   
- $\text{factor\_min} \le B^{\top}x \le \text{factor\_max}$  
  _Keep the portfolio's exposure to every factor within acceptable lower and upper bounds,
  and not too heavily tilted toward or against any single factor_  
- $\mathbf{1}^{\top}x = 0$  
  _**Dollar-neutral**: Total long positions = Total short positions._  
- $\lVert x \rVert_{1} \le 1$  
  _**Gross leverage** capped at 1. The total long and short exposure combined does not exceed 100% of the portfolio._  
- $\text{weights\_min} \le x \le \text{weights\_max}$  
  _No single stock can have a weight smaller than weights_min or larger than weights_max._  

1. **Objective & constraints**:  
The program above maximizes `αᵀx` under the variance, factor-exposure, neutrality, leverage, and position constraints (`AbstractOptimalHoldings`, `OptimalHoldings`).  
1. **Regularized**:  
Add an L2 penalty `+ λ‖x‖₂` to the objective to spread the book and curb concentration (`OptimalHoldingsRegualization`).  
1. **Strict factor + target weighting**:  
Swap the objective to *track a target book*: minimize `‖x − x*‖₂`, where `x*` is the demeaned, L1-normalized alpha vector , under the same constraints (`OptimalHoldingsStrictFactor`).  

The Alphalens evaluation ranks the candidate factors by annualized Sharpe ratio:

| Alpha factor | Annualized Sharpe |
| --- | --- |
| Mean Reversion 5-Day Sector-Neutral | **1.37** |
| Mean Reversion 5-Day Sector-Neutral (smoothed) | **1.27** |
| Momentum 1-Year | **1.13** |
| Overnight Sentiment (smoothed) | **0.45** |
| Overnight Sentiment | **0.12** |

**Sector-neutral mean reversion is the strongest signal**, and smoothing the overnight-sentiment
factor lifts it from near-noise (0.12) to a modest 0.45, while smoothing barely changes the
already-strong mean-reversion factor. The combined alpha vector feeds the optimizer above.

Mean daily return by factor quantile makes the same story visual: momentum and mean reversion
are near-monotonic across quantiles (a clean long-short spread), whereas overnight sentiment is
noisy and non-monotonic, consistent with its weak Sharpe.

![Alphalens mean return by factor quantile](images/alphalens_quantile_returns.png)

## Run it

This project pins an older scientific stack (Python 3.6 · Zipline 1.4.1), managed with
[pixi](https://pixi.sh) for a reproducible environment:

```bash
pixi install
pixi run jupyter lab alpha_research_and_factor_modeling.ipynb
```

> **Used:** python · pandas · numpy · zipline · alphalens · scikit-learn (PCA) · cvxpy · scipy

See [`alpha_research_and_factor_modeling.ipynb`](alpha_research_and_factor_modeling.ipynb) for the complete analysis.
