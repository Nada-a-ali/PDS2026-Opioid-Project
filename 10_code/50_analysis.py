"""Pre-post and difference-in-differences analysis for Florida (2010) and Washington (2012).

Input:  20_intermediate_data/analysis_county_year.parquet (from 40_merge_data.py)
Output: 30_results/figures/*.png  - diff-in-diff and pre-post plots with 95% CI bands,
        including did_combined.png (all four diff-in-diff panels in one 2x2 figure)
        30_results/*.csv - regression estimates, point-in-time effects,
        robustness checks, mortality missingness

Design (following the project handout):
  - Unit: county-year, counties with average population >= 100,000 (above_pop_cutoff).
  - Window: 2006-2015, the years covered by both ARCOS (2006-2019) and mortality
    (2003-2015), so both outcomes use the same years.
  - Policy year = first "post" year: FL 2010 (handout: treat as February 2010),
    WA 2012 (effective January 2, 2012).
  - Diff-in-diff regressions with county fixed effects and standard errors
    clustered by county:
      (1) level change:          y ~ county FE + post + post:treated
      (2) level + slope change:  handout Appendix A specification (2), with county
          FE absorbing the treated-group intercept.
  - Caveat: policies vary at the state level, but with only 4 states per comparison,
    state-clustered SEs are unreliable; county-clustered SEs may overstate precision.
  - Plots: separate lowess fits before and after the policy for the policy state
    and the controls, with 95% confidence bands from a county bootstrap
    (handout requirement: plots include standard-error bands).

One reusable set of functions runs every state/outcome combination; control
states are set in POLICIES (proposed, to confirm with the team).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.nonparametric.smoothers_lowess import lowess

PANEL = Path("20_intermediate_data/analysis_county_year.parquet")
FIG_DIR = Path("30_results/figures")
RESULTS = Path("30_results/did_results.csv")

YEARS = range(2006, 2016)

# Control states (rationale also in the memo, Section 3 and Appendix A6):
#   - their pre-policy trends in both outcomes were among the closest to the
#     policy state's, and
#   - they did not pass comparable pain-clinic ("pill mill") laws in the same period.
# Excluded: Texas and Louisiana (pain-clinic laws during the study period) and
# Georgia (possible spillover from Florida's crackdown; its pain clinics rose
# sharply after 2010). Parallel trends are checked by the "Pre-policy slope gap"
# estimate, and ALT_CONTROLS re-runs everything with other control groups.
POLICIES = {
    "FL": {"name": "Florida", "policy_year": 2010, "controls": ["PA", "MI", "OK"]},
    "WA": {"name": "Washington", "policy_year": 2012, "controls": ["CT", "MN", "MA"]},
}

# Robustness check: re-run the diff-in-diff with alternative control groups
ALT_CONTROLS = {
    "FL": [["CO", "AZ", "CA"], ["PA", "MI", "OK", "CO", "AZ", "CA"]],
    "WA": [["MN", "UT", "WI"], ["CT", "MN", "MA", "UT", "WI"]],
}
ROBUSTNESS = Path("30_results/did_robustness.csv")
POINT_IN_TIME = Path("30_results/did_point_in_time.csv")
MISSINGNESS = Path("30_results/mortality_missingness.csv")
ALT_CUTOFFS = [50_000, 150_000]

OUTCOMES = {
    "mme_per_capita": "Opioid shipments (MME per person)",
    "deaths_per_100k": "Reported overdose deaths per 100,000",
}

# Validated two-color palette (blue = policy state, orange = controls);
# controls are also dashed so the groups don't rely on color alone
COLORS = {"treated": "#257de0", "control": "#f47230"}


# 0. Input checks ----------------------------------------------------------------

REQUIRED_COLUMNS = ["State", "County", "Year", "Population", "avg_population",
                    "above_pop_cutoff", *OUTCOMES]


def validate_panel(panel):
    """Stop early if the merged panel is not what the analysis expects."""
    missing = [c for c in REQUIRED_COLUMNS if c not in panel.columns]
    assert not missing, f"Panel is missing required columns: {missing}"
    dupes = panel.duplicated(["State", "County", "Year"]).sum()
    assert dupes == 0, f"{dupes} duplicate county-years in the panel"
    assert (panel["Population"] > 0).all(), "Non-positive population"
    rate_cols = list(OUTCOMES) + [c for c in ["mme_per_capita_incl_bup"] if c in panel.columns]
    for col in rate_cols:
        values = panel[col].dropna()  # missing = not reported, allowed
        assert np.isfinite(values).all(), f"{col} has infinite values"
        assert (values >= 0).all(), f"{col} has negative values"
    states = set(POLICIES) | {s for cfg in POLICIES.values() for s in cfg["controls"]} \
        | {s for groups in ALT_CONTROLS.values() for g in groups for s in g}
    absent = states - set(panel["State"])
    assert not absent, f"States missing from the panel: {sorted(absent)}"
    years = set(panel["Year"])
    assert set(YEARS) <= years, f"Panel is missing years: {sorted(set(YEARS) - years)}"
    print(f"Panel checks passed: {len(panel):,} county-years")


# 1. Sample ----------------------------------------------------------------------

def prepare_sample(panel, state, policy_year, controls, min_pop=None, drop_years=()):
    """Keep the policy state and its controls; add treated / post / rel_year.

    min_pop: average-population cutoff (default: the panel's above_pop_cutoff flag).
    drop_years: years to leave out (robustness, e.g. Florida's transition year).
    """
    keep_pop = panel["above_pop_cutoff"] if min_pop is None else panel["avg_population"] >= min_pop
    df = panel[
        keep_pop
        & panel["State"].isin([state] + controls)
        & panel["Year"].isin(YEARS)
        & ~panel["Year"].isin(drop_years)
    ].copy()
    missing = set([state] + controls) - set(df["State"])
    assert not missing, f"No counties above the cutoff for: {missing}"

    df["county_id"] = df["State"] + " | " + df["County"]
    df["treated"] = (df["State"] == state).astype(int)
    df["post"] = (df["Year"] >= policy_year).astype(int)
    df["rel_year"] = df["Year"] - policy_year
    return df


# 2. Regressions -----------------------------------------------------------------

def fit(formula, data):
    """OLS with standard errors clustered by county; rows with a missing outcome are dropped."""
    outcome = formula.split("~")[0].strip()
    d = data.dropna(subset=[outcome])
    return smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["county_id"]})


def diff_in_diff(sample, outcome, year_fe=False):
    """Return the diff-in-diff estimates for one state/outcome.

    year_fe=True replaces the common post dummy in model 1 with year fixed effects
    (robustness: lets national shocks differ by year).
    """
    time_terms = "C(Year)" if year_fe else "post"
    level = fit(f"{outcome} ~ C(county_id) + {time_terms} + post:treated", sample)
    trend = fit(
        f"{outcome} ~ C(county_id) + rel_year + rel_year:treated + post + post:treated"
        " + post:rel_year + post:rel_year:treated",
        sample,
    )

    def est(model, term):
        ci = model.conf_int().loc[term]
        return model.params[term], model.bse[term], model.pvalues[term], ci[0], ci[1]

    rows = []
    for label, model, term in [
        ("DiD level change (model 1)", level, "post:treated"),
        ("DiD level change (model 2)", trend, "post:treated"),
        ("DiD slope change (model 2)", trend, "post:rel_year:treated"),
        ("Pre-policy slope gap (parallel trends check)", trend, "rel_year:treated"),
    ]:
        b, se, p, lo, hi = est(model, term)
        rows.append({"estimate": label, "coef": b, "se": se, "p_value": p, "ci_low": lo, "ci_high": hi})
    out = pd.DataFrame(rows)
    out["n_obs"] = int(level.nobs)
    out["n_counties"] = sample.dropna(subset=[outcome])["county_id"].nunique()
    return out


def point_in_time(sample, outcome):
    """Model-2 effect k years after the policy: level shift + k x slope change.

    This is the policy-associated departure from the policy state's extrapolated
    pre-policy trend (relative to the controls), with a 95% CI from the
    coefficient covariance matrix (statsmodels t_test).
    """
    trend = fit(
        f"{outcome} ~ C(county_id) + rel_year + rel_year:treated + post + post:treated"
        " + post:rel_year + post:rel_year:treated",
        sample,
    )
    rows = []
    for k in range(0, int(sample["rel_year"].max()) + 1):
        t = trend.t_test(f"post:treated + {k} * post:rel_year:treated = 0")
        lo, hi = np.asarray(t.conf_int()).ravel()
        rows.append({"years_after": k, "effect": float(np.asarray(t.effect).ravel()[0]),
                     "se": float(np.asarray(t.sd).ravel()[0]), "p_value": float(t.pvalue),
                     "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def missingness(sample, outcome):
    """Share of county-years with a missing outcome, by group and period."""
    d = sample.assign(group=np.where(sample["treated"] == 1, "policy state", "controls"),
                      period=np.where(sample["post"] == 1, "post", "pre"))
    return (d.groupby(["group", "period"])[outcome]
            .agg(n="size", missing_share=lambda x: x.isna().mean())
            .reset_index())


def pre_post(sample, outcome):
    """Policy state only: level and slope change at the policy year."""
    treated = sample[sample["treated"] == 1]
    model = fit(f"{outcome} ~ C(county_id) + rel_year + post + post:rel_year", treated)
    rows = []
    for label, term in [("Pre-post level change", "post"), ("Pre-post slope change", "post:rel_year")]:
        ci = model.conf_int().loc[term]
        rows.append({"estimate": label, "coef": model.params[term], "se": model.bse[term],
                     "p_value": model.pvalues[term], "ci_low": ci[0], "ci_high": ci[1]})
    out = pd.DataFrame(rows)
    out["n_obs"] = int(model.nobs)
    out["n_counties"] = treated.dropna(subset=[outcome])["county_id"].nunique()
    return out


# 3. Plots -----------------------------------------------------------------------

LOWESS_FRAC = 0.8      # share of the period's points used for each local fit
N_BOOT = 500           # bootstrap draws for the confidence bands
RNG_SEED = 720


def fit_line(data, outcome, x_range, seed=RNG_SEED):
    """Lowess fit of outcome on rel_year with a 95% confidence band.

    The band comes from a county-level bootstrap: counties are resampled with
    replacement (keeping all their years together, like the county-clustered
    regressions) and the lowess curve is refit on each draw.
    """
    d = data.dropna(subset=[outcome])
    grid = np.linspace(x_range[0], x_range[1], 50)

    def smooth(df):
        return lowess(df[outcome], df["rel_year"], frac=LOWESS_FRAC, it=0, xvals=grid)

    mean = smooth(d)
    by_county = {c: g for c, g in d.groupby("county_id")}
    counties = np.array(list(by_county))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(N_BOOT):
        pick = rng.choice(counties, size=len(counties), replace=True)
        boot = pd.concat([by_county[c] for c in pick])
        if boot["rel_year"].nunique() < 2:
            continue
        draws.append(smooth(boot))
    lo, hi = np.nanpercentile(np.vstack(draws), [2.5, 97.5], axis=0)
    return grid, mean, lo, hi


FIG_NOTE = ("Dots: unweighted yearly means of counties in the sample (average population >= 100,000).\n"
            "Lines: lowess fits, fit separately before and after the policy, with 95% bands (county bootstrap).")


def draw(ax, sample, outcome, groups, title):
    """Draw one policy-state panel (fits, bands, yearly means) on the given axes."""
    lo_year, hi_year = sample["rel_year"].min(), sample["rel_year"].max()

    for group, label in groups:
        g = sample[sample["treated"] == (1 if group == "treated" else 0)]
        color = COLORS[group]
        style = "-" if group == "treated" else "--"
        for period, rng in [(g[g["post"] == 0], (lo_year, -1)), (g[g["post"] == 1], (0, hi_year))]:
            if period[outcome].notna().sum() < 3:
                continue
            x, m, lo, hi = fit_line(period, outcome, rng)
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, m, style, color=color, linewidth=2)
        means = g.groupby("rel_year")[outcome].mean()
        ax.plot(means.index, means.values, "o", color=color, markersize=5,
                markeredgecolor="white", markeredgewidth=1)
        ax.plot([], [], style, marker="o", color=color, linewidth=2, label=label)  # legend entry

    ax.axvline(-0.5, color="#666666", linewidth=1, linestyle=":")
    ax.text(-0.4, 0.97, "Policy takes effect", transform=ax.get_xaxis_transform(),
            fontsize=8, color="#444444", va="top")
    ax.set_xlabel("Years relative to policy change")
    ax.set_ylabel(OUTCOMES[outcome])
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xticks(range(lo_year, hi_year + 1))
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)


def plot(sample, outcome, state, groups, path, title):
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    draw(ax, sample, outcome, groups, title)
    fig.text(0.01, 0.01, FIG_NOTE, fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_grid(panels, path):
    """Combine the four diff-in-diff panels into one 2x2 figure for the memo.

    panels: list of (sample, outcome, groups, title) in reading order
    (row 1 = Florida, row 2 = Washington; left = shipments, right = deaths).
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=200)
    for ax, (sample, outcome, groups, title) in zip(axes.flat, panels):
        draw(ax, sample, outcome, groups, title)
    fig.text(0.01, 0.01, FIG_NOTE, fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.5)
    fig.savefig(path)
    plt.close(fig)


# 4. Run everything --------------------------------------------------------------

def main():
    panel = pd.read_parquet(PANEL)
    validate_panel(panel)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    grid_panels = []
    for state, cfg in POLICIES.items():
        sample = prepare_sample(panel, state, cfg["policy_year"], cfg["controls"])
        controls = ", ".join(cfg["controls"])
        print(f"\n{cfg['name']} ({cfg['policy_year']}) vs {controls}: "
              f"{sample[sample.treated == 1].county_id.nunique()} treated counties, "
              f"{sample[sample.treated == 0].county_id.nunique()} control counties")

        for outcome, label in OUTCOMES.items():
            did = diff_in_diff(sample, outcome)
            pp = pre_post(sample, outcome)
            for df_ in (did, pp):
                df_.insert(0, "outcome", outcome)
                df_.insert(0, "state", state)
                results.append(df_)
            print(f"  {label}")
            print(pd.concat([did, pp])[["estimate", "coef", "se", "p_value"]]
                  .round(3).to_string(index=False))

            did_groups = [("treated", cfg["name"]), ("control", f"Controls ({controls})")]
            plot(sample, outcome, state, did_groups,
                 FIG_DIR / f"{state}_{outcome}_did.png",
                 f"{cfg['name']}: {label}, policy state vs. controls")
            grid_panels.append((sample, outcome, did_groups, f"{cfg['name']}: {label}"))
            plot(sample, outcome, state, [("treated", cfg["name"])],
                 FIG_DIR / f"{state}_{outcome}_prepost.png",
                 f"{cfg['name']}: {label}, before vs. after (pre-post)")

    plot_grid(grid_panels, FIG_DIR / "did_combined.png")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(results).to_csv(RESULTS, index=False)

    # Point-in-time effects and mortality missingness
    pit, miss = [], []
    for state, cfg in POLICIES.items():
        sample = prepare_sample(panel, state, cfg["policy_year"], cfg["controls"])
        for outcome in OUTCOMES:
            p = point_in_time(sample, outcome)
            p.insert(0, "outcome", outcome)
            p.insert(0, "state", state)
            pit.append(p)
        m = missingness(sample, "deaths_per_100k")
        m.insert(0, "state", state)
        miss.append(m)
    pd.concat(pit).to_csv(POINT_IN_TIME, index=False)
    pd.concat(miss).to_csv(MISSINGNESS, index=False)

    # Robustness: same models under alternative choices
    robust = []
    for state, cfg in POLICIES.items():
        variants = [("main", dict(controls=cfg["controls"]))]
        variants += [(f"controls: {', '.join(c)}", dict(controls=c)) for c in ALT_CONTROLS[state]]
        variants += [(f"cutoff {c:,}", dict(controls=cfg["controls"], min_pop=c)) for c in ALT_CUTOFFS]
        variants += [("year fixed effects (model 1)", dict(controls=cfg["controls"], year_fe=True))]
        variants += [("deaths: always-observed counties", dict(controls=cfg["controls"], balanced=True))]
        if state == "FL":
            variants += [("excluding 2010", dict(controls=cfg["controls"], drop_years=(2010,)))]
        if "mme_per_capita_incl_bup" in panel.columns:
            variants += [("shipments incl. buprenorphine", dict(controls=cfg["controls"], incl_bup=True))]
        for name, opts in variants:
            sample = prepare_sample(panel, state, cfg["policy_year"], opts["controls"],
                                    min_pop=opts.get("min_pop"), drop_years=opts.get("drop_years", ()))
            for outcome in OUTCOMES:
                if opts.get("incl_bup"):
                    if outcome != "mme_per_capita":
                        continue
                    sample_ = sample.assign(mme_per_capita=sample["mme_per_capita_incl_bup"])
                else:
                    sample_ = sample
                if opts.get("balanced"):
                    if outcome != "deaths_per_100k":
                        continue
                    n_years = sample["Year"].nunique()
                    complete = sample_.groupby("county_id")[outcome].transform(
                        lambda x: len(x) == n_years and x.notna().all()
                    )
                    s_ = sample_[complete]
                else:
                    s_ = sample_
                d = diff_in_diff(s_, outcome, year_fe=opts.get("year_fe", False))
                d.insert(0, "variant", name)
                d.insert(0, "outcome", outcome)
                d.insert(0, "state", state)
                robust.append(d)
    pd.concat(robust).to_csv(ROBUSTNESS, index=False)
    print(f"\nSaved {RESULTS}, {POINT_IN_TIME}, {MISSINGNESS}, {ROBUSTNESS}, and figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
