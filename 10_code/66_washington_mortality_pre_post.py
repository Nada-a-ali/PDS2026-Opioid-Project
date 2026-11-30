import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm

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

# Plot annual averages and separate pre/post linear trends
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

# Fit a separate linear trend for each period
for period, label, color in [
    (pre, "Pre-policy trend", "tab:blue"),
    (post, "Post-policy trend", "tab:orange"),
]:
    years = period["Year"].to_numpy()

    # Use county observations to estimate the trend
    rows = wa[wa["Year"].isin(years)].dropna(subset=["deaths_per_100k", "County"])

    x = rows["Year"].to_numpy() - POLICY_YEAR
    X = sm.add_constant(x)

    model = sm.OLS(rows["deaths_per_100k"], X).fit(
        cov_type="cluster",
        cov_kwds={"groups": rows["County"]},
    )

    # Predict the fitted trend for each year
    X_pred = sm.add_constant(years - POLICY_YEAR)
    fitted = model.predict(X_pred)

    # Calculate uncertainty around the fitted trend
    covariance = np.asarray(model.cov_params())
    se = np.sqrt(np.sum((X_pred @ covariance) * X_pred, axis=1))

    plt.plot(years, fitted, label=label, color=color)

    plt.fill_between(
        years,
        fitted - 1.96 * se,
        fitted + 1.96 * se,
        color=color,
        alpha=0.2,
    )

plt.axvline(POLICY_YEAR, linestyle="--", color="gray", label="Policy year")

plt.xlabel("Year")
plt.ylabel("Mean county overdose deaths per 100,000 residents")
plt.title("Washington: Drug Overdose Mortality Before and After the 2012 Policy")
plt.legend()
plt.tight_layout()
plt.savefig("30_results/figures/washington_mortality_pre_post.png", dpi=300, bbox_inches="tight")
plt.show()
