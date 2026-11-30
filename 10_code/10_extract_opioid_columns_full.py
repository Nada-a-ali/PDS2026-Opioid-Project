"""Extract ARCOS shipment columns directly from a ZIP archive, in batches.

By default, input and output files use project-relative paths:
- Input: 00_source_data/arcos_all.zip
- Output: 20_intermediate_data/arcos_mme_selected_columns.parquet

Set ARCOS_INPUT_ZIP and ARCOS_OUTPUT_PARQUET environment variables
to override these default locations.

The ZIP is streamed; its large TSV is never fully decompressed onto disk.
"""

from pathlib import Path
import time
import zipfile
import os

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# File paths and configuration
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

INPUT_ZIP = Path(
    os.environ.get(
        "ARCOS_INPUT_ZIP",
        str(PROJECT_DIR / "00_source_data" / "arcos_all.zip"),
    )
).expanduser()

OUTPUT_PARQUET = Path(
    os.environ.get(
        "ARCOS_OUTPUT_PARQUET",
        str(PROJECT_DIR / "20_intermediate_data" / "arcos_mme_selected_columns.parquet"),
    )
).expanduser()

BATCH_SIZE = 100_000

# Columns needed from the shipment data for analysis preparation
SELECTED_COLUMNS = [
    "BUYER_DEA_NO",
    "BUYER_BUS_ACT",
    "BUYER_STATE",
    "BUYER_COUNTY",
    "BUYER_ZIP",
    "TRANSACTION_CODE",
    "NDC_NO",
    "DRUG_NAME",
    "Measure",
    "TRANSACTION_DATE",
    "MME_Conversion_Factor",
    "Dosage_Strength",
    "MME",
    "DOSAGE_UNIT",
    "CALC_BASE_WT_IN_GM",
]

# Convert these fields to the same numerical type in every batch
NUMERIC_COLUMNS = [
    "MME_Conversion_Factor",
    "Dosage_Strength",
    "MME",
    "DOSAGE_UNIT",
    "CALC_BASE_WT_IN_GM",
]


def main():
    if not INPUT_ZIP.is_file():
        raise FileNotFoundError(
            f"ZIP file not found: {INPUT_ZIP}\n"
            "Set ARCOS_INPUT_ZIP to the location of arcos_all.zip."
        )

    start = time.time()
    total_rows = 0
    chunk_count = 0
    invalid_numeric = {col: 0 for col in NUMERIC_COLUMNS}
    writer = None
    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    temp_output = OUTPUT_PARQUET.with_name(OUTPUT_PARQUET.name + ".partial")

    try:
        with zipfile.ZipFile(INPUT_ZIP, "r") as archive:
            # The uploaded PDS notebook refers to this entry name.
            tsv_name = "arcos_all.tsv"
            if tsv_name not in archive.namelist():
                raise ValueError(
                    f"{tsv_name!r} not found in ZIP. "
                    f"Contents: {archive.namelist()[:10]}"
                )

            with archive.open(tsv_name) as stream:
                actual_columns = pd.read_csv(stream, sep="\t", nrows=0).columns.tolist()
            missing = [col for col in SELECTED_COLUMNS if col not in actual_columns]
            if missing:
                raise ValueError(f"Missing columns from source TSV: {missing}")

            with archive.open(tsv_name) as stream:
                chunks = pd.read_csv(
                    stream,
                    sep="\t",
                    usecols=SELECTED_COLUMNS,
                    chunksize=BATCH_SIZE,
                    dtype=str,
                    keep_default_na=False,
                )
                for chunk in chunks:
                    # Preserve the requested column order, even when the TSV differs.
                    chunk = chunk[SELECTED_COLUMNS].copy()
                    for col in NUMERIC_COLUMNS:
                        raw = chunk[col].str.strip()
                        converted = pd.to_numeric(raw, errors="coerce")
                        invalid_numeric[col] += int(
                            ((raw != "") & converted.isna()).sum()
                        )
                        chunk[col] = converted.astype("float64")

                    # Verify that the selected columns are in the expected order
                    if chunk.columns.tolist() != SELECTED_COLUMNS:
                        raise ValueError("Unexpected column order")

                    # Verify that numeric columns have the expected data types
                    if not all(
                        pd.api.types.is_float_dtype(chunk[col])
                        for col in NUMERIC_COLUMNS
                    ):
                        raise TypeError("Numeric columns have incorrect data types")

                    table = pa.Table.from_pandas(chunk, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(
                            str(temp_output), table.schema, compression="zstd"
                        )
                    writer.write_table(table)
                    total_rows += len(chunk)
                    chunk_count += 1
                    if chunk_count % 10 == 0:
                        print(
                            f"Processed {total_rows:,} rows ({chunk_count:,} chunks)",
                            flush=True,
                        )

        if total_rows == 0:
            raise ValueError("The source TSV contained no data rows.")
    except BaseException:
        if writer is not None:
            writer.close()
        temp_output.unlink(missing_ok=True)
        raise
    else:
        if writer is not None:
            writer.close()
        temp_output.replace(OUTPUT_PARQUET)

    print(f"\nCompleted: {total_rows:,} rows across {chunk_count:,} chunks")
    print(f"Output: {OUTPUT_PARQUET}")
    print(f"Elapsed time: {(time.time() - start) / 60:.1f} minutes")
    print("Nonblank numeric values that could not be parsed:", invalid_numeric)

    # Validate final Parquet output
    result = pq.ParquetFile(OUTPUT_PARQUET)

    if result.metadata.num_rows != total_rows:
        raise ValueError("Output row count mismatch")

    if result.schema_arrow.names != SELECTED_COLUMNS:
        raise ValueError("Output columns do not match selected columns")

    print("Output rows (metadata):", result.metadata.num_rows)
    print("Output columns:", result.schema_arrow.names)
    print("Final output validation passed.")


if __name__ == "__main__":
    main()
