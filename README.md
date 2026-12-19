# Bayesian Dynamic Nelson–Siegel Yield Curve Modeling

**Graduate statistics group project | University of Illinois Urbana-Champaign | STAT 431 (Applied Bayesian Analysis) | December 2026**

This project models U.S. Treasury constant maturity yields over time using a Bayesian hierarchical dynamic Nelson–Siegel (DNS) framework. The objective is to characterize the term structure, estimate persistent latent factors, quantify posterior uncertainty, and diagnose where the model falls short relative to a classical monthly OLS benchmark.

## Results at a glance

| Diagnostic | Initial extended run | Regularized final run |
|---|---:|---:|
| Total retained MCMC draws | 6,000 | 8,000 |
| Maximum R-hat (rounded) | 1.32 | 1.00 |
| Minimum bulk effective sample size | 11 | 1,258 |
| Minimum tail effective sample size | 32 | 1,482 |

Regularization improved sampling diagnostics; it did **not** improve unweighted in-sample RMSE over OLS. For the final fit, the monthly OLS benchmark achieved RMSE 0.09702 and MAE 0.07823 percentage points, versus Bayesian DNS RMSE 0.13763 and MAE 0.07986. The Bayesian formulation contributes time dynamics and uncertainty estimates, rather than a guarantee of lower error.

![Estimated level, slope and curvature with uncertainty intervals](factor_trajectories.png)

## Data

The original dataset contains 2,609 weekday observations from January 2016 through December 2025; 2,499 are complete across all ten maturity series. Selecting the last complete day per month yields 120 term structures (1,200 maturity-month observations), without interpolation.

Source: Board of Governors of the Federal Reserve System, H.15 Selected Interest Rates, via [FRED Treasury yields data list](https://fredaccount.stlouisfed.org/public/datalist/1388). Series: DGS3MO, DGS6MO, DGS1, DGS2, DGS3, DGS5, DGS7, DGS10, DGS20, DGS30. Use daily frequency, retain missing values, and export the specified date range.

These are constant-maturity **par yields**, not zero-coupon yields; DNS is used as a descriptive model. Yields are measured in percentage points and maturities in months.

## Method

1. Select the last complete observation per month and construct Nelson–Siegel loadings with fixed decay 0.0609.
2. Fit classical Nelson–Siegel separately at each date via ordinary least squares.
3. Model latent level, slope, and curvature as independent stationary AR(1) processes with hierarchical priors and maturity-specific normal errors.
4. Sample the posterior with PyMC NUTS; add a 0.02 percentage-point lower bound to observation error standard deviations in the regularized specification.
5. Assess convergence using R-hat, bulk/tail ESS, trace plots and divergences; evaluate posterior predictive coverage, residuals and sensitivity to model specifications.

![Observed and fitted curves for selected dates](fitted_yield_curves.png)

Posterior results indicate persistent level and slope factors, with larger innovation variability in curvature. Some long-maturity residuals remain systematic and autocorrelated. Posterior predictive coverage is an in-sample diagnostic rather than a forecast-performance claim. The full group report also studied extensions; this repository focuses on the original and regularized model workflow.

## Run locally

Python 3.11 recommended. Download the ten daily FRED series above and save a combined CSV as `data/treasury_yields.csv`, with an `observation_date` column and the ten exact series IDs as columns. Missing values should be blank or NA. The raw data is not redistributed.

```bash
python -m venv .venv
# Activate: source .venv/bin/activate (macOS/Linux)
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python regularized.py --eda-only
python prior_predictive.py
python regularized.py --draws 2000 --tune 2000 --cores 4
```

To compare the original model, run `python baseline.py --draws 1500 --tune 2000 --cores 4`. For a quick sampling smoke test, reduce draws/tune substantially (the resulting diagnostics are not suitable for inference). Use `--decay`, `--prior-scale`, and (regularized model only) `--sigma-floor` for sensitivity runs, and specify a distinct `--out` path for each run.

Outputs include monthly data, benchmark metrics, posterior draws, summaries, trace plots and predictive diagnostic plots. Generated results and raw data are ignored by Git; original selected plots and summary tables included here are from the submitted analysis. Full MCMC runs are computationally intensive and results may vary across software versions.

## Repository contents

| File | Purpose |
|---|---|
| `baseline.py` | Original hierarchical dynamic model and OLS baseline |
| `regularized.py` | Final regularized specification and model diagnostics |
| `prior_predictive.py` | Prior predictive simulation |
| `requirements.txt` | Python dependencies |
| `benchmark.csv` | Original in-sample fit metrics (percentage points) |
| `convergence_diagnostics.csv` | Convergence diagnostics from the final report |
| `posterior_predictive_checks.csv` | Maturity-level coverage, residual means and autocorrelation |
| Selected PNGs | Original model figures |

## Credits and scope

Group project by **Amritha Barani, Alex Condon, Rushil Bhupta, and Yaru Guan**. The final report credits Rushil with original Bayesian model implementation, MCMC diagnostics, regularization, prior predictive simulation, OLS comparison, residual analysis, and report preparation. The other team members contributed data and literature context, mathematical formulation, posterior interpretation, and advanced extensions and validation. This portfolio repository includes the core model workflow, not the complete group report or every extension. Paths and command-line controls were made portable for the portfolio.

## References

- Nelson, C. R., & Siegel, A. F. (1987). Parsimonious modeling of yield curves. [doi:10.1086/296409](https://doi.org/10.1086/296409).
- Diebold, F. X., & Li, C. (2006). Forecasting the term structure of government bond yields. [doi:10.1016/j.jeconom.2005.03.004](https://doi.org/10.1016/j.jeconom.2005.03.004).
- Federal Reserve Board, H.15 Selected Interest Rates, via [FRED](https://fredaccount.stlouisfed.org/public/datalist/1388).
- [U.S. Treasury yield curve methodology](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology).
