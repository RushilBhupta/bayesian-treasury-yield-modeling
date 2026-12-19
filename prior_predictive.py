
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Output folder and random seed
parser = argparse.ArgumentParser(description="Simulate from the DNS prior.")
parser.add_argument("--csv", default="data/treasury_yields.csv")
parser.add_argument("--out", default="outputs/prior_predictive")
args = parser.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True, parents=True)

rng = np.random.default_rng(431)

# Simulation settings
n_sim = 2000
T = 120
decay = 0.0609

cols = [
    "DGS3MO", "DGS6MO", "DGS1", "DGS2",
    "DGS3", "DGS5", "DGS7", "DGS10",
    "DGS20", "DGS30"
]

tau = np.array([3, 6, 12, 24, 36,
                60, 84, 120, 240, 360])

# Load observed data for comparison
d = pd.read_csv(
    args.csv,
    parse_dates=["observation_date"]
).sort_values("observation_date")

d = d[d.observation_date.between(
    "2016-01-01", "2025-12-31"
)]

m = d.dropna(subset=cols).groupby(
    d.observation_date.dt.to_period("M")
).tail(1)

assert len(m) == T
y_obs = m[cols].to_numpy()

# Nelson-Siegel factor loadings
a = -np.expm1(-decay * tau) / (decay * tau)
b = a - np.exp(-decay * tau)

X = np.column_stack([
    np.ones(len(tau)), a, b
])

# Draw parameters from the priors
mu = rng.normal(
    loc=[3, 0, 0],
    scale=3,
    size=(n_sim, 3)
)

phi = rng.uniform(
    -1, 1, size=(n_sim, 3)
)

q = np.abs(rng.normal(
    0, 1, size=(n_sim, 3)
))

sigma = 0.02 + np.abs(rng.normal(
    0, 0.5, size=(n_sim, len(tau))
))

# Simulate latent AR(1) factors
f = np.zeros((n_sim, T, 3))

# Stationary initial distribution
f[:, 0, :] = rng.normal(
    loc=mu,
    scale=q / np.sqrt(1 - phi**2)
)

# Monthly factor transitions
for t in range(1, T):
    f[:, t, :] = (
        mu
        + phi * (f[:, t-1, :] - mu)
        + rng.normal(0, q)
    )

# Simulate yields from observation model
y_prior = (
    f @ X.T
    + rng.normal(
        0, sigma[:, None, :],
        size=(n_sim, T, len(tau))
    )
)

# Prior predictive summaries
flat = y_prior.reshape(-1, len(tau))

lower, median, upper = np.quantile(
    flat, [0.025, 0.5, 0.975], axis=0
)

summary = pd.DataFrame({
    "Maturity": cols,
    "Prior_Mean": flat.mean(axis=0),
    "Prior_SD": flat.std(axis=0),
    "Prior_2.5%": lower,
    "Prior_Median": median,
    "Prior_97.5%": upper,
    "Observed_Min": y_obs.min(axis=0),
    "Observed_Max": y_obs.max(axis=0),
    "Percent_Negative": 100 * (flat < 0).mean(axis=0),
    "Percent_Above_15": 100 * (flat > 15).mean(axis=0)
})

summary.to_csv(
    out / "prior_predictive_summary.csv",
    index=False
)

# Plot prior predictive intervals
plt.figure(figsize=(9, 5))

plt.fill_between(
    tau / 12, lower, upper,
    alpha=0.25,
    label="95% prior predictive interval"
)

plt.plot(
    tau / 12, median,
    linewidth=2,
    label="Prior predictive median"
)

plt.plot(
    tau / 12, y_obs.min(axis=0),
    "--", label="Observed minimum"
)

plt.plot(
    tau / 12, y_obs.max(axis=0),
    "--", label="Observed maximum"
)

plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("Maturity (years)")
plt.ylabel("Yield (%)")
plt.title("Prior Predictive Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    out / "prior_predictive.png",
    dpi=200
)
plt.close()

# Plot sample yield curves from the prior
plt.figure(figsize=(9, 5))

for i in range(100):
    plt.plot(
        tau / 12,
        y_prior[i, 0, :],
        alpha=0.15,
        color="steelblue"
    )

plt.axhline(0, color="black", linewidth=0.8)
plt.xlabel("Maturity (years)")
plt.ylabel("Yield (%)")
plt.title("100 Simulated Prior Predictive Yield Curves")
plt.tight_layout()

plt.savefig(
    out / "prior_curves.png",
    dpi=200
)
plt.close()

# Print results
print("\nPRIOR PREDICTIVE SUMMARY\n")
print(summary.round(3).to_string(index=False))

print("\nOverall percentage of negative yields:",
      round(100 * (y_prior < 0).mean(), 3))

print("Overall percentage of yields above 15%:",
      round(100 * (y_prior > 15).mean(), 3))

print("\nPrior predictive simulation completed.")
print("Results saved in:", out)

