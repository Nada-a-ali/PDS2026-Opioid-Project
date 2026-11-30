"""Aggregate ARCOS shipments to total MME per county-year.

Input:  the shipment-level parquet written by 10_code/10_extract_opioid_columns_full.py
        (one row per shipment, ~6 GB). Read from 20_intermediate_data/ by default; set
        ARCOS_SHIPMENTS_PARQUET to use another location.
Output: 20_intermediate_data/arcos_county_year.parquet
        columns: State, arcos_county, Year, mme_total, mme_total_incl_bup, n_shipments
        (mme_total_incl_bup includes buprenorphine, for a robustness check)

Shipment measure (proposed to the team; see "Measure" below):
    mme_total for a county-year = sum of MME over shipments that are
      - sales (TRANSACTION_CODE == "S")
      - to buyers that dispense to patients (pharmacies, practitioners, hospitals)
      - not buprenorphine (EXCLUDE_BUPRENORPHINE; mainly an addiction-treatment
        drug with a debated MME factor). mme_total_incl_bup keeps it, for a
        robustness check from the same run.
    MME = active ingredient grams x 1000 x MME_Conversion_Factor, i.e. weight
    adjusted for drug strength, so different opioids can be added up.

Why filter: diagnostics on the full file (759,908,394 rows, 2006-2019) show
  - sales (S) are 663M rows but only 0.37% of MME; codes Y (52%) and P (47%)
    hold almost all of it (confirm their meaning in the data dictionary)
  - analytical labs (52.8%) and manufacturers (45.9%) receive almost all MME;
    pharmacies, hospitals, and practitioners together receive under 0.1%
  - buprenorphine is 80.9% of all MME (mostly bulk powder)
So summing every row would measure labs and factories, not opioids reaching
patients. Data quality: 0 unreadable dates, 72 rows with missing MME.

DuckDB is used because it reads the 6 GB parquet directly without loading it
all into memory.
"""

import os
from pathlib import Path

import duckdb

# Default location inside the project (not tracked by Git because
# .gitignore excludes *.parquet). Set ARCOS_SHIPMENTS_PARQUET to use another location.
ARCOS_SHIPMENTS_PARQUET = Path(
    os.environ.get(
        "ARCOS_SHIPMENTS_PARQUET",
        "20_intermediate_data/arcos_mme_selected_columns.parquet",
    )
).expanduser()

OUTPUT = Path("20_intermediate_data/arcos_county_year.parquet")

# Buyers that dispense opioids to patients
DISPENSING_BUYERS = [
    "CHAIN PHARMACY",
    "RETAIL PHARMACY",
    "PRACTITIONER",
    "HOSPITAL/CLINIC",
    "HOSP/CLINIC-VA",
    "MLP-NURSE PRACTITIONER",
]

EXCLUDE_BUPRENORPHINE = True

# Most shipments with an unusable date or MME that will be dropped (and reported)
# before the script stops instead
MAX_BAD_ROWS = 100

# Years the full ARCOS file covers (confirmed by the diagnostics)
EXPECTED_YEARS = set(range(2006, 2020))


def diagnostics(parquet_path):
    """Summarize the full shipment file BEFORE filtering, to check the filters.

    Prints MME totals and row counts by transaction code, buyer type, and drug,
    plus rows whose date or MME is unusable. Review this output with the team
    before relying on DISPENSING_BUYERS and EXCLUDE_BUPRENORPHINE.
    """
    src = f"read_parquet('{parquet_path}')"
    total = duckdb.sql(f"SELECT SUM(MME) FROM {src}").fetchall()[0][0]
    for col in ["TRANSACTION_CODE", "BUYER_BUS_ACT", "DRUG_NAME"]:
        print(f"\n--- MME by {col} ---")
        print(duckdb.sql(f"""
            SELECT {col}, COUNT(*) AS rows, SUM(MME) AS mme,
                   ROUND(100 * SUM(MME) / {total}, 2) AS pct_of_mme
            FROM {src} GROUP BY 1 ORDER BY mme DESC NULLS LAST
        """).df().to_string(index=False))
    print("\n--- Data quality ---")
    print(duckdb.sql(f"""
        SELECT COUNT(*) AS rows,
               SUM(CASE WHEN TRY_CAST(TRANSACTION_DATE AS DATE) IS NULL THEN 1 ELSE 0 END) AS bad_dates,
               SUM(CASE WHEN MME IS NULL THEN 1 ELSE 0 END) AS missing_mme,
               SUM(CASE WHEN MME < 0 THEN 1 ELSE 0 END) AS negative_mme,
               SUM(CASE WHEN isinf(MME) OR isnan(MME) THEN 1 ELSE 0 END) AS nonfinite_mme,
               SUM(CASE WHEN DRUG_NAME IS NULL THEN 1 ELSE 0 END) AS null_drug,
               SUM(CASE WHEN BUYER_STATE IS NULL THEN 1 ELSE 0 END) AS null_state,
               MIN(TRY_CAST(TRANSACTION_DATE AS DATE)) AS first_date,
               MAX(TRY_CAST(TRANSACTION_DATE AS DATE)) AS last_date
        FROM {src}
    """).df().to_string(index=False))


def aggregate_arcos(parquet_path, exclude_buprenorphine=EXCLUDE_BUPRENORPHINE):
    """Return total MME and shipment counts per buyer state, county, and year."""
    if not Path(parquet_path).is_file():
        raise FileNotFoundError(
            f"Shipment parquet not found: {parquet_path}\n"
            "Set the ARCOS_SHIPMENTS_PARQUET environment variable to its location."
        )

    buyers = ", ".join(f"'{b}'" for b in DISPENSING_BUYERS)
    # Buprenorphine is kept in the filtered rows so both totals (with and without
    # it) come from one pass over the file; mme_total applies the exclusion.
    main_drugs = "DRUG_NAME <> 'BUPRENORPHINE'" if exclude_buprenorphine else "TRUE"

    filtered = f"""
        SELECT *, YEAR(TRY_CAST(TRANSACTION_DATE AS DATE)) AS Year
        FROM read_parquet('{parquet_path}')
        WHERE TRANSACTION_CODE = 'S'
          AND BUYER_BUS_ACT IN ({buyers})
          AND BUYER_STATE <> 'AK'
          AND DRUG_NAME IS NOT NULL
    """

    # Report shipments with unusable dates or MME. A handful are dropped (the full
    # file has 72 missing-MME rows out of ~760 million, 1 of them among kept
    # shipments); stop if there are more than MAX_BAD_ROWS.
    bad = duckdb.sql(f"""
        SELECT SUM(CASE WHEN Year IS NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN MME IS NULL THEN 1 ELSE 0 END)
        FROM ({filtered})
    """).fetchall()[0]
    bad_dates, missing_mme = int(bad[0] or 0), int(bad[1] or 0)
    print(f"Kept shipments dropped: {bad_dates:,} unreadable dates, {missing_mme:,} missing MME")
    assert bad_dates <= MAX_BAD_ROWS, f"{bad_dates:,} kept shipments have an unreadable TRANSACTION_DATE"
    assert missing_mme <= MAX_BAD_ROWS, f"{missing_mme:,} kept shipments have missing MME"
    filtered = f"SELECT * FROM ({filtered}) WHERE Year IS NOT NULL AND MME IS NOT NULL"

    # Sales with a NULL drug name or buyer state are excluded above, so count them
    nulls = duckdb.sql(f"""
        SELECT SUM(CASE WHEN DRUG_NAME IS NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN BUYER_STATE IS NULL THEN 1 ELSE 0 END)
        FROM read_parquet('{parquet_path}')
        WHERE TRANSACTION_CODE = 'S' AND BUYER_BUS_ACT IN ({buyers})
    """).fetchall()[0]
    print(f"Dispensing sales excluded for a missing value: "
          f"{int(nulls[0] or 0):,} missing drug name, {int(nulls[1] or 0):,} missing buyer state")

    # Negative MME may be legitimate adjustments, so report rather than drop
    neg = duckdb.sql(f"SELECT COUNT(*), SUM(MME) FROM ({filtered}) WHERE MME < 0").fetchall()[0]
    print(f"Kept shipments with negative MME: {neg[0]:,} (total {neg[1] or 0:,.0f} MME)")

    query = f"""
        SELECT State_, arcos_county, Year,
               SUM(MME) FILTER (WHERE {main_drugs}) AS mme_total,  -- NULL if only buprenorphine
               SUM(MME) AS mme_total_incl_bup,
               SUM(CASE WHEN {main_drugs} THEN 1 ELSE 0 END) AS n_shipments
        FROM (SELECT BUYER_STATE AS State_, BUYER_COUNTY AS arcos_county, Year, MME, DRUG_NAME
              FROM ({filtered}))
        GROUP BY 1, 2, 3
        ORDER BY 1, 2, 3
    """
    return duckdb.sql(query).df().rename(columns={"State_": "State"})


def check(df):
    assert len(df) > 0, "No county-years after filtering"
    assert not df.duplicated(["State", "arcos_county", "Year"]).any(), "Duplicate county-years"
    assert (df["mme_total"].dropna() >= 0).all(), "Negative MME totals"
    assert (df["mme_total_incl_bup"] >= 0).all(), "Negative MME totals (incl. buprenorphine)"
    print(f"County-years with only buprenorphine (no main total): {df['mme_total'].isna().sum()}")
    assert "AK" not in set(df["State"]), "Alaska should be dropped"
    if os.environ.get("SKIP_YEAR_CHECK") != "1":  # only for testing on a sample
        assert set(df["Year"]) == EXPECTED_YEARS, (
            f"Unexpected ARCOS years: {sorted(set(df['Year']) ^ EXPECTED_YEARS)}"
        )

    n_blank = (df["arcos_county"].isna() | (df["arcos_county"].str.strip() == "")).sum()
    print(f"{len(df):,} county-years, years {df['Year'].min()}-{df['Year'].max()}")
    print(f"County-years with a blank county name (cannot be matched): {n_blank}")


if __name__ == "__main__":
    # Run with RUN_DIAGNOSTICS=1 the first time on the full file and review
    # the output with the team before trusting the filters above.
    if os.environ.get("RUN_DIAGNOSTICS") == "1":
        diagnostics(ARCOS_SHIPMENTS_PARQUET)

    arcos = aggregate_arcos(ARCOS_SHIPMENTS_PARQUET)
    check(arcos)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    arcos.to_parquet(OUTPUT, index=False)
    print(f"Saved {OUTPUT}")
