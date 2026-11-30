"""Merge population, overdose mortality, and ARCOS shipments into one county-year panel.

Inputs:
  - Population and mortality: 20_intermediate_data/pop_full.parquet and
    20_intermediate_data/mortality_wide.parquet, written by 20_mortality_pop.py
    (run that script first).
  - ARCOS county-year MME totals: 20_intermediate_data/arcos_county_year.parquet,
    built by 30_arcos_county_year.py.
Output:
  - 20_intermediate_data/analysis_county_year.parquet: one row per county-year,
    2003-2015, every county except Alaska, with a flag for the population cutoff.

Key decisions (documented for the memo appendix):
  1. Population is the base of the merge, so county-years with no reported
     deaths or shipments are kept (as missing, never as zero).
  2. reported_overdose_deaths = sum of the D1-D4 categories the CDC reports.
     The CDC hides any category under 10, and every county-year has at least one
     hidden category, so this is a LOWER BOUND on true overdose deaths: each
     hidden category is 0-9 deaths (the CDC omits zeros too), so the true total is at most
     9 x (4 - n_categories_reported) higher.
  3. Sample restriction (professor's advice): counties whose average population
     over 2003-2015 is at least POP_CUTOFF. Using the average keeps each county
     in or out for every year, so counties do not drop in and out over time.
  4. ARCOS lists counties by name only, so names are standardized and matched to
     the Census names. Every name that fails to match is printed.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

POPULATION = Path("20_intermediate_data/pop_full.parquet")
MORTALITY = Path("20_intermediate_data/mortality_wide.parquet")
ARCOS_COUNTY_YEAR = Path("20_intermediate_data/arcos_county_year.parquet")
OUTPUT = Path("20_intermediate_data/analysis_county_year.parquet")

POP_CUTOFF = 100_000  # PROPOSED, to confirm with the team (see cutoff table)

# Stop if more than this share of total ARCOS MME cannot be matched to a county
MAX_UNMATCHED_MME_SHARE = 0.01
YEARS = range(2003, 2016)  # mortality data covers 2003-2015

# Manual fixes for ARCOS county names that the standardization cannot match.
# Format: (State, ARCOS county name): Census county name
MANUAL_COUNTY_FIXES = {
    # ARCOS lists Virginia independent cities without "city"
    ("VA", "SALEM"): "Salem city",
    ("VA", "RADFORD"): "Radford city",
    # Shannon County, SD was renamed Oglala Lakota County in 2015
    ("SD", "SHANNON"): "Oglala Lakota County",
}
# Known limitation: Virginia independent cities that share a name with a
# Virginia county (Bedford, Fairfax, Franklin, Richmond, Roanoke) appear in
# ARCOS without "city", so their shipments are matched to the county of the
# same name. Revisit only if Virginia is chosen as a control state.

# Counties whose Census name changed between the 2000s and 2010s files, which
# otherwise split one county into two half-series. Mapped to the newer name.
# (Bedford city, VA merged into Bedford County in 2013 and simply ends in 2009;
# it is far below the population cutoff, so it is left as is.)
# (20_mortality_pop.py already unifies LaSalle Parish, LA as "La Salle Parish".)
HARMONIZE_COUNTY_NAMES = {
    ("SD", "Shannon County"): "Oglala Lakota County",
}
# The FIPS codes each renamed county is allowed to have (old and new)
ALLOWED_RENAMED_FIPS = {
    ("SD", "Oglala Lakota County"): {"46113", "46102"},
}


# 1. Load population and mortality -------------------------------------------

def load_population_and_mortality():
    """Read the cleaned population and mortality tables from 20_mortality_pop.py."""
    for f in (POPULATION, MORTALITY):
        assert f.is_file(), f"{f} not found; run 10_code/20_mortality_pop.py first"
    population = pd.read_parquet(POPULATION)
    mortality = pd.read_parquet(MORTALITY)

    # Drop Alaska by full state name: a few Alaska areas have no FIPS match, so
    # their 2-letter State is blank and a State == "AK" filter would miss them
    population = population[population["STNAME"] != "Alaska"]
    missing_state = population[population["State"].isna()]
    assert missing_state.empty, (
        f"Population rows with no state code:\n{missing_state[['STNAME', 'County']].drop_duplicates()}"
    )

    population = population.rename(columns={"County Code": "fips"})
    population = population[["State", "County", "Year", "Population", "fips"]]

    # Drop Alaska (handout) and give renamed counties one consistent name
    population = harmonize_names(population[population["State"] != "AK"])
    mortality = harmonize_names(mortality[mortality["State"] != "AK"])

    # One FIPS code per county: renamed counties can have a code in only some
    # years, so take the code the county has in any year
    # Renamed counties legitimately have two codes (Shannon 46113 became
    # Oglala Lakota 46102); every other county must have exactly one
    codes = population.dropna(subset=["fips"]).groupby(["State", "County"])["fips"].agg(set)
    for county, found in codes.items():
        allowed = ALLOWED_RENAMED_FIPS.get(county)
        if allowed is not None:
            assert found <= allowed, f"{county} has unexpected FIPS codes {found - allowed}"
        else:
            assert len(found) == 1, f"{county} has more than one FIPS code: {found}"
    # Use each county's most recent code
    population = population.sort_values("Year")
    population["fips"] = population.groupby(["State", "County"])["fips"].transform("last")
    return population, mortality


def harmonize_names(df):
    df = df.copy()
    for (state, old), new in HARMONIZE_COUNTY_NAMES.items():
        df.loc[(df["State"] == state) & (df["County"] == old), "County"] = new
    return df


def total_overdose_deaths(mortality):
    """Sum D1-D4 into one numeric column; all-hidden county-years stay missing."""
    codes = ["D1", "D2", "D3", "D4"]
    counts = mortality[codes].apply(pd.to_numeric, errors="coerce")  # already numeric; safe either way
    out = mortality[["State", "County", "Year"]].copy()
    out["reported_overdose_deaths"] = counts.sum(axis=1, min_count=1)
    # How complete the total is: how many of D1-D4 were reported (not hidden).
    # Every county-year has at least one hidden category, so "any hidden" would
    # be True everywhere; the count is more informative. D1 (unintentional)
    # is by far the largest category.
    out["n_categories_reported"] = counts.notna().sum(axis=1)
    out["d1_reported"] = counts["D1"].notna()
    out["mortality_fips"] = mortality["County Code"].astype(str).values
    return out.dropna(subset=["reported_overdose_deaths"])


# 2. Match ARCOS county names to Census names ---------------------------------

SUFFIXES = r"\s+(COUNTY|PARISH|BOROUGH|CENSUS AREA|MUNICIPALITY|CITY AND BOROUGH)$"


def standardize_county(name):
    """Turn 'St. Joseph County' and 'ST JOSEPH' into the same key 'STJOSEPH'.

    ' city' is kept on purpose: some states have both a county and a separate
    city with the same name (e.g. Baltimore County and Baltimore city, MD).
    """
    if pd.isna(name):
        return np.nan
    s = str(name).upper().strip()
    s = s.replace("Ñ", "N")
    s = re.sub(SUFFIXES, "", s)
    s = re.sub(r"\bSAINT\b", "ST", s)
    s = re.sub(r"\bSAINTE\b", "STE", s)
    return re.sub(r"[^A-Z]", "", s)  # drop spaces, periods, apostrophes, hyphens


def add_census_names_to_arcos(arcos, population):
    """Attach the Census county name to each ARCOS row; report what fails."""
    census = population[["State", "County"]].drop_duplicates()
    census["key"] = census["County"].map(standardize_county)

    clashes = census[census.duplicated(["State", "key"], keep=False)]
    assert clashes.empty, f"Two Census counties share a standardized name:\n{clashes}"

    total_mme = arcos["mme_total"].sum()

    # Out of scope: territories (PR, GU, VI, MP, AS, PW) and military mail
    # codes (AA, AE, AP) are not in the Census county data
    in_scope = arcos["State"].isin(census["State"].unique())
    dropped = arcos[~in_scope].groupby("State")["mme_total"].sum().sort_values(ascending=False)
    print(f"Dropped ARCOS rows outside the analysis states (50 states + DC, minus Alaska) "
          f"({dropped.sum() / total_mme:.2%} of MME): {', '.join(dropped.index)}")
    arcos = arcos[in_scope].copy()

    # Blank county names cannot be matched to any county
    blank = arcos["arcos_county"].isna() | (arcos["arcos_county"].str.strip() == "")
    blank_by_state = arcos[blank].groupby("State")["mme_total"].sum()
    print(f"Dropped rows with a blank county name ({blank_by_state.sum() / total_mme:.4%} of MME)")
    for st in ["FL", "WA"]:
        if st in blank_by_state.index:
            st_share = blank_by_state[st] / arcos.loc[arcos["State"] == st, "mme_total"].sum()
            print(f"  {st}: {st_share:.4%} of the state's MME has a blank county")
    arcos = arcos[~blank].copy()

    fixed = arcos.apply(
        lambda r: MANUAL_COUNTY_FIXES.get((r["State"], r["arcos_county"])), axis=1
    )
    arcos["key"] = arcos["arcos_county"].map(standardize_county)
    arcos.loc[fixed.notna(), "key"] = fixed[fixed.notna()].map(standardize_county)

    matched = arcos.merge(census, on=["State", "key"], how="left", validate="many_to_one")

    unmatched = matched[matched["County"].isna()]
    share = unmatched["mme_total"].sum() / total_mme
    if not unmatched.empty:
        summary = (
            unmatched.groupby(["State", "arcos_county"], dropna=False)["mme_total"]
            .sum()
            .sort_values(ascending=False)
        )
        print(f"\nARCOS counties with no Census match ({share:.2%} of total MME):")
        print(summary.to_string())
        print("Add these to MANUAL_COUNTY_FIXES if they are real counties.")
    if not unmatched.empty:
        by_state = (unmatched.groupby("State")["mme_total"].sum()
                    / arcos.groupby("State")["mme_total"].sum()).dropna()
        print("Unmatched share of each state's MME:")
        print(by_state.sort_values(ascending=False).map("{:.4%}".format).to_string())
    assert share <= MAX_UNMATCHED_MME_SHARE, (
        f"{share:.2%} of MME is unmatched (limit {MAX_UNMATCHED_MME_SHARE:.0%}); "
        "fix the names above before building the panel"
    )
    for st in ["FL", "WA"]:
        st_unmatched = unmatched[unmatched["State"] == st]
        assert st_unmatched.empty, f"Unmatched {st} counties:\n{st_unmatched['arcos_county'].unique()}"

    # Several ARCOS spellings can map to one county, so add them up
    return (
        matched.dropna(subset=["County"])
        .groupby(["State", "County", "Year"], as_index=False)[["mme_total", "mme_total_incl_bup", "n_shipments"]]
        .sum(min_count=1)  # keep NaN when no spelling has a value
    )


# 3. Build the panel ------------------------------------------------------------

def build_panel(population, deaths, arcos):
    panel = population[population["State"] != "AK"].copy()
    panel = panel[panel["Year"].isin(YEARS)]

    unmatched_deaths = deaths.merge(panel[["State", "County", "Year"]], how="left",
                                    indicator=True).query("_merge == 'left_only'")
    print(f"Reported-death county-years not in the population panel: {len(unmatched_deaths)}")
    if len(unmatched_deaths):
        print(unmatched_deaths[["State", "County", "Year", "reported_overdose_deaths"]].to_string(index=False))
    assert len(unmatched_deaths) == 0, "Some reported deaths would be lost in the merge"

    panel = panel.merge(deaths, on=["State", "County", "Year"], how="left",
                        validate="one_to_one")
    # Renamed counties may report either their old or new code
    allowed_ok = pd.Series(
        [m in ALLOWED_RENAMED_FIPS.get((st, c), set())
         for st, c, m in zip(panel["State"], panel["County"], panel["mortality_fips"])],
        index=panel.index,
    )
    has_both = panel["mortality_fips"].notna() & panel["fips"].notna()
    mismatch = panel[has_both & (panel["mortality_fips"] != panel["fips"]) & ~allowed_ok]
    assert mismatch.empty, (
        "Mortality and population FIPS codes disagree:\n"
        f"{mismatch[['State', 'County', 'Year', 'fips', 'mortality_fips']].drop_duplicates(['State', 'County'])}"
    )
    panel = panel.drop(columns="mortality_fips")
    panel = panel.merge(arcos, on=["State", "County", "Year"], how="left",
                        validate="one_to_one")

    panel["deaths_per_100k"] = panel["reported_overdose_deaths"] / panel["Population"] * 100_000
    panel["mme_per_capita"] = panel["mme_total"] / panel["Population"]
    panel["mme_per_capita_incl_bup"] = panel["mme_total_incl_bup"] / panel["Population"]

    avg_pop = panel.groupby(["State", "County"])["Population"].transform("mean")
    panel["avg_population"] = avg_pop
    panel["above_pop_cutoff"] = avg_pop >= POP_CUTOFF

    return panel.sort_values(["State", "County", "Year"]).reset_index(drop=True)


def check(panel, arcos_years):
    assert not panel.duplicated(["State", "County", "Year"]).any(), "Duplicate county-years"
    years_per_county = panel.groupby(["State", "County"])["Year"].nunique()
    partial = years_per_county[years_per_county < len(YEARS)]
    assert set(partial.index) <= {("VA", "Bedford city")}, f"Counties with missing years:\n{partial}"
    assert "AK" not in set(panel["State"]), "Alaska should be dropped"
    assert set(panel["Year"]) == set(YEARS), "Unexpected years"
    assert (panel["Population"] > 0).all(), "Non-positive population"
    assert {"FL", "WA"} <= set(panel["State"]), "Policy states missing"
    for col in ["deaths_per_100k", "mme_per_capita", "mme_per_capita_incl_bup"]:
        values = panel[col].dropna()
        assert np.isfinite(values).all(), f"Non-finite values in {col}"
        assert (values >= 0).all(), f"Negative values in {col}"
    ids = panel[["State", "County", "fips"]].drop_duplicates().dropna(subset=["fips"])
    shared = ids[ids["fips"].duplicated(keep=False)]
    assert shared.empty, f"Several counties share one FIPS code:\n{shared}"
    no_fips = panel.loc[panel["above_pop_cutoff"] & panel["fips"].isna(), ["State", "County"]].drop_duplicates()
    assert no_fips.empty, f"Counties above the cutoff without a FIPS code:\n{no_fips}"

    sample = panel[panel["above_pop_cutoff"]]
    in_arcos = sample["Year"].isin(arcos_years)
    print(f"\nPanel: {len(panel):,} county-years, {panel[['State','County']].drop_duplicates().shape[0]:,} counties")
    print(f"Above the {POP_CUTOFF:,} cutoff: {sample[['State','County']].drop_duplicates().shape[0]:,} counties")
    print(f"  missing deaths: {sample['reported_overdose_deaths'].isna().mean():.1%}")
    print(f"  missing shipments (within ARCOS years {min(arcos_years)}-{max(arcos_years)}): "
          f"{sample.loc[in_arcos, 'mme_total'].isna().mean():.1%}")
    for st in ["FL", "WA"]:
        s = sample[sample["State"] == st]
        print(f"  {st}: {s['County'].nunique()} counties, "
              f"missing deaths {s['reported_overdose_deaths'].isna().mean():.1%}, "
              f"missing shipments {s.loc[s['Year'].isin(arcos_years), 'mme_total'].isna().mean():.1%}")


if __name__ == "__main__":
    population, mortality = load_population_and_mortality()
    deaths = total_overdose_deaths(mortality)

    arcos_raw = pd.read_parquet(ARCOS_COUNTY_YEAR)
    arcos = add_census_names_to_arcos(arcos_raw, population)

    panel = build_panel(population, deaths, arcos)
    check(panel, arcos_years=sorted(arcos_raw["Year"].unique()))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUTPUT, index=False)
    print(f"\nSaved {OUTPUT}")
