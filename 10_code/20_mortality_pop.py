# 1. Mortality Data

# 1.1 Import and append raw mortality data
# Import required library
import pandas as pd
import numpy as np
from pathlib import Path

# Create file path
mortality_files = [
    Path(f"00_source_data/US_VitalStatistics/Underlying Cause of Death, {year}.txt")
    for year in range(2003, 2016)
]
assert len(mortality_files) == 13, "Expected 13 mortality files!"
print(f"No of mortality files for appending: {len(mortality_files)}")

# Append all 13 files, excluding footer information after "---"
mortality_raw = pd.concat(
    [
        pd.read_csv(file, sep="\t", dtype=str).loc[
            lambda df: ~df["Notes"].eq("---").cummax()
        ]
        for file in mortality_files
    ],
    ignore_index=True,
)

# Validate raw dataset
assert not mortality_raw["Notes"].eq("---").any(), "Footer rows detected"
print(f"Total observations after appending raw mortality data: {mortality_raw.shape}")


# 1.2 Clean mortality data and selected only relevant columns
# Check missing values across all columns
print(mortality_raw.isna().sum())


# Check whether Year and Year Code are identical
print(
    f'Check for match value between Year vs Year Code: {(mortality_raw["Year"] == mortality_raw["Year Code"]).value_counts()}'
)

# Drop Notes and Year Code column
mortality_int = mortality_raw.drop(columns=["Notes", "Year Code"])

# Keep only drug overdose categories D1-D4
mortality_int = mortality_int[
    mortality_int["Drug/Alcohol Induced Cause Code"].isin(["D1", "D2", "D3", "D4"])
].copy()

# Standardize County Code to five-character FIPS strings
mortality_int["County Code"] = (
    mortality_int["County Code"].astype("string").str.strip().str.zfill(5)
)

# Verify all mortality county codes contain exactly five digits
assert mortality_int["County Code"].str.fullmatch(r"\d{5}").fillna(False).all(), "Invalid County Code detected."

# Convert death counts to numeric, preserving missing values as NaN
mortality_int["Deaths"] = pd.to_numeric(
    mortality_int["Deaths"], errors="coerce"
)

# Check missing death counts after conversion
print(
    f'Number of missing death counts: '
    f'{mortality_int["Deaths"].isna().sum()}'
)

# 1.3 Transform from long to wide
# Convert overdose categories into separate columns
mortality_wide = mortality_int.pivot(
    index=["County", "County Code", "Year"],
    columns="Drug/Alcohol Induced Cause Code",
    values="Deaths",
).reset_index()

# Convert year columns into integer
mortality_wide["Year"] = mortality_wide["Year"].astype(float).astype(int)

# Remove the column index name
mortality_wide.columns.name = None

# Rename County to County_State
mortality_wide = mortality_wide.rename(columns={"County": "County_State"})

# Split County_State into County_New and State
mortality_wide[["County", "State"]] = mortality_wide["County_State"].str.rsplit(
    ", ", n=1, expand=True
)

# Standardize county names in mortality data to match population data
mortality_wide["County"] = mortality_wide["County"].replace(
    {
        "Anchorage Borough": "Anchorage Municipality",
        "Dona Ana County": "Doña Ana County",
        "La Porte County": "LaPorte County",
        "Mc Kean County": "McKean County",
    }
)

# Export mortality dataset to Parquet
mortality_wide.to_parquet("20_intermediate_data/mortality_wide.parquet", index=False)

# 2. Population Data
# 2.1 Import population datasets
pop_2009 = pd.read_csv("00_source_data/co-est00int-tot.csv", encoding="latin1")
pop_2015 = pd.read_excel("00_source_data/co-est2020int-pop.xlsx", header=3)

# 2.2 Clean 2000 - 2009 population data and selected only relevant columns
# Only keep necessary column and select county level dataset (SUMLEV = 50)
pop_2009_int = pop_2009.loc[
    pop_2009["SUMLEV"] == 50,
    [
        "STNAME",
        "CTYNAME",
        "POPESTIMATE2003",
        "POPESTIMATE2004",
        "POPESTIMATE2005",
        "POPESTIMATE2006",
        "POPESTIMATE2007",
        "POPESTIMATE2008",
        "POPESTIMATE2009",
    ],
].copy()

# Update name of county variables
pop_2009_int = pop_2009_int.rename(columns={"CTYNAME": "County"})

# Validate all years columns between 2003-2009 are available
assert all(
    f"POPESTIMATE{year}" in pop_2009_int.columns for year in range(2003, 2010)
), "Missing population year columns"

# Transform population data from wide to long format
pop_2009_long = pop_2009_int.melt(
    id_vars=["STNAME", "County"], var_name="Year", value_name="Population"
)

# Update year column
pop_2009_long["Year"] = pop_2009_long["Year"].str.replace("POPESTIMATE", "").astype(int)

# 2.3 Clean 2010 - 2015 population data and selected only relevant columns
# Keep county-state name and population estimates for 2011–2015
pop_2015_int = pop_2015.loc[
    pop_2015["Unnamed: 0"].astype(str).str.startswith("."),
    ["Unnamed: 0", 2010, 2011, 2012, 2013, 2014, 2015],
].copy()

# Rename columns
pop_2015_int = pop_2015_int.rename(columns={"Unnamed: 0": "County_State"})

# Split county and state names
pop_2015_int[["CTYNAME", "STNAME"]] = (
    pop_2015_int["County_State"].str.lstrip(".").str.rsplit(",", n=1, expand=True)
)

# Remove extra spaces
pop_2015_int["CTYNAME"] = pop_2015_int["CTYNAME"].str.strip()
pop_2015_int["STNAME"] = pop_2015_int["STNAME"].str.strip()

# Update name of county variables
pop_2015_int = pop_2015_int.rename(columns={"CTYNAME": "County"})

# Convert 2011–2015 population data from wide to long
pop_2015_long = pop_2015_int.melt(
    id_vars=["County_State", "STNAME", "County"],
    value_vars=[2010, 2011, 2012, 2013, 2014, 2015],
    var_name="Year",
    value_name="Population",
)

# Convert Year to integer
pop_2015_long["Year"] = pop_2015_long["Year"].astype(int)

# 2.4 Append both population dataset to create 2003 - 2015 version and merge state code
pop_full = pd.concat(
    [
        pop_2009_long[["STNAME", "County", "Year", "Population"]],
        pop_2015_long[["STNAME", "County", "Year", "Population"]],
    ],
    ignore_index=True,
)

# Standardize La Salle Parish in Lousiana across datasets
pop_full["County"] = pop_full["County"].replace("LaSalle Parish", "La Salle Parish")

# 3. FIPS Data
# 3.1 Clean and transform FIPS data before merging

# Import national state and county FIPS codes
state_fips = pd.read_csv("https://walkerke.r-universe.dev/tigris/data/fips_codes/csv", dtype=str)

# Combine state and county code to create 5 digit FIPS
state_fips["County Code"] = state_fips["state_code"] + state_fips["county_code"]

# Standardize name in the FIPS reference table to match population data
state_fips["county"] = state_fips["county"].replace("Dona Ana County", "Doña Ana County")
state_fips["county"] = state_fips["county"].replace("LaSalle Parish", "La Salle Parish")

# Exclude U.S. territories and county equivalents outside the study period
state_fips = state_fips.loc[
    ~state_fips["state"].isin(["PR", "GU", "AS", "MP", "VI", "UM"]) &
    ~state_fips["County Code"].isin([
        # Historical county equivalents retired before 2003
        "02231", "12025", "30113", "51780", "51560",
        # Connecticut planning regions introduced in 2022
        "09110", "09120", "09130", "09140", "09150",
        "09160", "09170", "09180", "09190"
    ])
].copy()

# Verify all county codes contain exactly five digits
assert state_fips["County Code"].str.fullmatch(r"\d{5}").fillna(False).all(), "Invalid County Code detected."

# 3.2 Merge state & county code into the population dataset
# There will be some unmatch county from Alaska, which will eventually get drop in the final merge
pop_full = pop_full.merge(
    state_fips[["state", "state_code", "state_name", "county_code", "county", "County Code"]],
    left_on=["STNAME", "County"],
    right_on=["state_name", "county"],
    how="left",
    validate="many_to_one",
    indicator=True,
)

# Remove temporary columns
pop_full = pop_full.drop(columns=["state_name","county", "_merge"])

# Update name of state variables
pop_full = pop_full.rename(columns={"state": "State"})

# Validate unique State-County-Year combinations
assert not pop_full.duplicated(
    subset=["State", "County", "Year"]
).any(), "Duplicate State-County-Year combinations found"

# Validate that there are 2003–2015 years
assert set(pop_full["Year"]) == set(range(2003, 2016)), "Missing or unexpected years"

# Sort by state, county and year
pop_full = pop_full.sort_values(["STNAME", "County", "Year"]).reset_index(drop=True)

print(f"Total observations after appending population data: {pop_full.shape}")

# Export full population dataset to Parquet
pop_full.to_parquet("20_intermediate_data/pop_full.parquet", index=False)

# 4. Merge between mortality and population data
mortality_pop = mortality_wide.merge(
    pop_full,
    left_on=["State", "County", "Year", "County Code"],
    right_on=["State", "County", "Year", "County Code"],
    how="left",
    validate="one_to_one",
    indicator=True,
)

# Check final merge results
print(mortality_pop["_merge"].value_counts())

# Summarize unmatched county-years by state and merge status
print(mortality_pop.loc[mortality_pop["_merge"] != "both"]
      .groupby(["State", "_merge"], observed=True).size())

# Check and display county-years with missing population
print("County-years with missing population:", mortality_pop["Population"].isna().sum())
print(mortality_pop.loc[mortality_pop["Population"].isna()])

# Remove temporary columns
mortality_pop = mortality_pop.drop(columns=["_merge"])

# Count unique State-County combinations in both datasets
print("Unique counties in mortality:", mortality_wide[["State", "County", "County Code"]].drop_duplicates().shape[0])
print("Unique counties in population:", pop_full[["State", "County", "County Code"]].drop_duplicates().shape[0])

# Count unique State-County-Year combinations
print("Unique State-County-Year combinations in mortality:", mortality_wide[["State", "County", "Year"]].drop_duplicates().shape[0])
print("Unique State-County-Year combinations in population:", pop_full[["State", "County", "Year"]].drop_duplicates().shape[0])
print("Unique State-County-Year combinations in merged data:", mortality_pop[["State", "County", "Year"]].drop_duplicates().shape[0])

# Export merged mortality and population dataset to Parquet
mortality_pop.to_parquet("20_intermediate_data/mortality_pop.parquet", index=False)