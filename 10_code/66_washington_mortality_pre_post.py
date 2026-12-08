import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

# Analysis parameters
START_YEAR = 2006
END_YEAR = 2015
POLICY_YEAR = 2012

# Load data
df = pd.read_parquet("20_intermediate_data/analysis_county_year.parquet")

# Check that the required columns exist
required_columns = [
    "State",
    "County",
    "Year",
    "fips",
    "above_pop_cutoff",
    "deaths_per_100k",
]

assert set(required_columns).issubset(
    df.columns
), "Missing required columns in the dataset."

# Check that each county has only one observation per year
assert not df.duplicated(
    subset=["fips", "Year"]
).any(), "Duplicate county-year observations detected."

# Check that reported mortality rates are non-negative
assert df["deaths_per_100k"].dropna().ge(0).all(), "Negative mortality rates detected."

# Use 2006-2015 because opioid shipment data are available for these years
# Restrict analysis to counties meeting the 100,000 population cutoff
wa = df[
    (df["State"] == "WA")
    & (df["above_pop_cutoff"])
    & (df["Year"].between(START_YEAR, END_YEAR))
].copy()

# Calculate annual mean reported overdose mortality
annual = (
    wa.groupby("Year", as_index=False)["deaths_per_100k"]
    .mean()
    .rename(columns={"deaths_per_100k": "mean"})
)

# Plot annual averages and separate pre/post lowess curves
plt.figure(figsize=(9, 5))

plt.scatter(
    annual["Year"],
    annual["mean"],
    label="Mean across counties",
    zorder=3,
)

# Separate years before and after the 2012 policy
pre = annual[annual["Year"] < POLICY_YEAR]
post = annual[annual["Year"] >= POLICY_YEAR]

# Fit a separate lowess curve for each period, with a 95% band from a
# county bootstrap (resample counties with replacement, keeping each county's
# years together, and refit the curve on each draw)
LOWESS_FRAC = 0.8
N_BOOT = 500
rng = np.random.default_rng(720)

for period, label, color in [
    (pre, "Pre-policy trend (lowess)", "tab:blue"),
    (post, "Post-policy trend (lowess)", "tab:orange"),
]:
    years = period["Year"].to_numpy()
    grid = np.linspace(years.min(), years.max(), 50)

    # Use county observations to estimate the curve
    rows = wa[wa["Year"].isin(years)].dropna(subset=["deaths_per_100k", "County"])

    def smooth(data):
        return lowess(data["deaths_per_100k"], data["Year"], frac=LOWESS_FRAC, it=0, xvals=grid)

    fitted = smooth(rows)

    by_county = {c: g for c, g in rows.groupby("County")}
    counties = np.array(list(by_county))
    draws = []
    for _ in range(N_BOOT):
        boot = pd.concat([by_county[c] for c in rng.choice(counties, size=len(counties))])
        if boot["Year"].nunique() >= 2:
            draws.append(smooth(boot))
    lower, upper = np.nanpercentile(np.vstack(draws), [2.5, 97.5], axis=0)

    plt.plot(grid, fitted, label=label, color=color)
    plt.fill_between(grid, lower, upper, color=color, alpha=0.2)

plt.axvline(POLICY_YEAR, linestyle="--", color="gray", label="Policy year")

plt.xlabel("Year")
plt.ylabel("Mean county overdose deaths per 100,000 residents")
plt.title("Washington: Drug Overdose Mortality Before and After the 2012 Policy")
plt.legend()
plt.tight_layout()
plt.savefig("30_results/figures/washington_mortality_pre_post.png", dpi=300, bbox_inches="tight")
plt.show()
