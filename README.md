# Estimating the Impact of Opioid Control Policies

Team project for IDS 720 Practical Data Science (Duke MIDS).
Team: Nada Ali, Annemarie Horn, Viola Thadtanone.

We estimate the effect of opioid prescribing regulations in **Florida (2010)** and **Washington (2012)** on:

1. opioid shipments per person, and
2. drug overdose deaths per 100,000 residents,

using pre-post and difference-in-differences comparisons against control states, at the county-year level.

## Repository layout

```
scripts/extract_opioid_columns_full.py   ARCOS zip -> shipment-level parquet (selected columns)
mortality_pop.py                          CDC mortality + Census population -> dataset/intermediate/
arcos_county_year.py                      shipment parquet -> MME per county-year
merge_data.py                             population + mortality + ARCOS -> final county-year panel
analysis.py                               pre-post + difference-in-differences: figures and result tables
dataset/raw/                              Census population files
dataset/US_VitalStatistics/               CDC mortality files (not in Git; add locally)
dataset/intermediate/                     cleaned tables (parquet)
dataset/final/                            final analysis dataset (parquet)
```

## Setup

```
pip install -r requirements.txt
```

Data that is not in the repository (shared team OneDrive):

- `arcos_all.zip`: raw ARCOS shipments (Washington Post)
- `arcos_mme_selected_columns.parquet`: output of the extraction script (~6 GB)
- `US_VitalStatistics/`: the 13 CDC mortality files; place them in `dataset/US_VitalStatistics/`

## Running the pipeline

Run from the repository root, in this order:

1. **Extract ARCOS columns** (only if you don't already have the parquet; slow):
   ```
   ARCOS_INPUT_ZIP=path/to/arcos_all.zip python scripts/extract_opioid_columns_full.py
   ```
2. **Clean mortality and population:**
   ```
   python mortality_pop.py
   ```
3. **Aggregate ARCOS to county-years.** By default this reads `dataset/raw/arcos_mme_selected_columns.parquet`
   (not tracked by Git); set `ARCOS_SHIPMENTS_PARQUET` if the file is elsewhere:
   ```
   ARCOS_SHIPMENTS_PARQUET=path/to/arcos_mme_selected_columns.parquet python arcos_county_year.py
   ```
   Add `RUN_DIAGNOSTICS=1` to print MME by transaction code, buyer type, and drug first.
4. **Build the final panel:**
   ```
   python merge_data.py
   ```

5. **Run the analysis:**
   ```
   python analysis.py
   ```
   Writes the diff-in-diff and pre-post figures to `outputs/figures/` and the estimates to
   `outputs/` (main results, point-in-time effects, robustness checks, mortality missingness).
   Policy years and control states are set in `POLICIES` at the top of the script.

Final dataset: `dataset/final/analysis_county_year.parquet`, one row per county-year (2003-2015), with
population, FIPS, reported overdose deaths, MME totals, `deaths_per_100k`, `mme_per_capita`,
and an `above_pop_cutoff` flag.

## Key data decisions

- **Shipment measure:** total MME (morphine milligram equivalents) of sales (`TRANSACTION_CODE = "S"`)
  to pharmacies, practitioners, and hospitals, excluding buprenorphine. Most MME in ARCOS goes to
  analytical labs and manufacturers, not to patients, so unfiltered totals would be misleading.
- **Overdose deaths:** sum of CDC codes D1-D4. The CDC hides counts under 10, so this is a lower bound.
  Suppressed values are kept as missing, never filled in.
- **Sample:** counties with average 2003-2015 population of at least 100,000, which keeps 33 Florida
  and 12 Washington counties with little missing mortality data. Alaska is excluded.
- **County matching:** ARCOS lists counties by name only; names are standardized and matched to Census
  names, with a few documented manual fixes (see `merge_data.py`).
