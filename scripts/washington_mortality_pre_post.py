import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm

# Load data
df = pd.read_parquet("dataset/final/analysis_county_year.parquet")

# Select Washington counties above the population cutoff
wa = df[
    (df["State"] == "WA") & (df["above_pop_cutoff"]) & (df["Year"].between(2006, 2015))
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
    label="Annual mean",
    zorder=3,
)

# Separate years before and after the 2012 policy
pre = annual[annual["Year"] < 2012]
post = annual[annual["Year"] >= 2012]

# Fit a separate linear trend for each period
for period, label, color in [
    (pre, "Pre-policy trend", "tab:blue"),
    (post, "Post-policy trend", "tab:orange"),
]:
    years = period["Year"].to_numpy()

    # Use county observations to estimate the trend
    rows = wa[wa["Year"].isin(years)].dropna(subset=["deaths_per_100k", "County"])

    x = rows["Year"].to_numpy() - 2012
    X = sm.add_constant(x)

    model = sm.OLS(rows["deaths_per_100k"], X).fit(
        cov_type="cluster",
        cov_kwds={"groups": rows["County"]},
    )

    # Predict the fitted trend for each year
    X_pred = sm.add_constant(years - 2012)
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

plt.axvline(2012, linestyle="--", color="gray", label="Policy year")

plt.xlabel("Year")
plt.ylabel("Reported overdose deaths per 100,000 residents")
plt.title("Washington: Opioid Mortality Before and After the 2012 Policy")
plt.legend()
plt.tight_layout()
plt.savefig("washington_mortality_pre_post.png", dpi=300, bbox_inches="tight")
plt.show()
