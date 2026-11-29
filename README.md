# CMAI: RAN KPI data preparation

Prepares LTE measurements for cell-specific drift detection: up to 100 cells, 84 days, hourly aggregation, and chronological 49/14/21-day baseline/validation/test partitions.

## Setup and demo (PowerShell, from repository root)

Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m cmai.prepare demo --output data/raw/demo.csv
.\.venv\Scripts\python.exe -m cmai.prepare inspect --input data/raw/demo.csv
.\.venv\Scripts\python.exe -m cmai.prepare run --input data/raw/demo.csv --config configs/preparation.json --output data/processed/demo
```

The deterministic synthetic demo has three cells and produces 6,048 hourly rows: 3,528 baseline, 1,008 validation, 1,512 test. It is software test data, not research evidence. Existing demo files and nonempty output directories are protected; use new destinations to rerun. Set PYTHONPATH again in each new terminal. Activation is unnecessary when using the environment's Python directly.

## Real data

1. Obtain and extract Dataset_03 from the source cited in the research proposal. Preserve the original archive and measurements. No automatic download occurs.
2. Inspect a CSV with `python -m cmai.prepare inspect --input path/to/file.csv --delimiter ","` using your environment's Python.
3. Copy `configs/preparation.json` to `configs/local.json`. Map timestamp, cell, technology and KPI source columns, delimiter, technology value and source timezone. Set technology_column to null only for inputs already restricted to LTE. Set timestamp_format for ambiguous dates (for example `%d/%m/%Y %H:%M`). Offset-aware inputs retain their offsets; naive timestamps use the configured timezone; outputs use UTC.
4. Verify units and aggregation. Defaults assume percentage PRB utilization (0–100), CQI (0–15), interval data volume summed hourly, and mean active users. These are configurable assumptions; the real archive schema has not been verified. Cumulative counters need reset-aware differencing upstream. Long-form tables need pivoting upstream. Weighted ratios require their numerator/denominator counters upstream.
5. Set start to an explicit ISO timestamp aligned to an hour. Otherwise the earliest valid input timestamp's UTC date is used. The 84-day window uses UTC and exact 24-hour days. Change split days as needed.
6. Run:

```powershell
.\.venv\Scripts\python.exe -m cmai.prepare run --input data/raw/Dataset_03 --config configs/local.json --output data/processed/run01
```

Input accepts one CSV, several CSV paths, or directories recursively containing CSVs. Include only files sharing the configured wide schema: one cell/timestamp row with all KPI columns. Cell IDs retain leading zeroes. Other columns are ignored.

## Processing and outputs

- Chunked CSV reads, technology filtering, UTC normalization, invalid-key removal, exact deduplication. Conflicting cell/timestamp duplicates fail for source correction.
- Invalid, nonnumeric, infinite and out-of-range KPI values become missing and are counted.
- KPI-specific hourly aggregation requires four valid samples per KPI by default. Partial hours, including incomplete volume totals, remain missing. Adjust min_samples_per_hour to the source cadence.
- Cells are ranked by their lowest individual KPI baseline coverage, with deterministic cell-ID ties. Up to 100 cells meeting 90% coverage are selected using baseline data only. Fewer cells may qualify; inspect the report before claiming target counts.
- A complete cell/hour grid is partitioned chronologically. Bounded past-only filling runs within each cell and partition, resetting at split boundaries. Remaining gaps stay missing. Set forward_fill_hours to 0 to disable filling, especially if it would distort traffic volumes. No backward fill, interpolation, scaling or future fitting occurs.
- Outputs: baseline.parquet, validation.parquet, test.parquet, config.json and quality_report.json. The report includes input SHA-256 hashes, row counts, selected cells, baseline coverage, UTC window and remaining missingness.

Parquet columns include cell_id, UTC timestamp, split, KPIs and per-KPI __missing (before fill) and __imputed flags. Fit downstream scalers/detectors on baseline only and preserve flags when interpreting filled measurements.

```python
import pandas as pd
baseline = pd.read_parquet("data/processed/run01/baseline.parquet")
print(baseline.head())
```

Filtered observations and the hourly grid remain in memory despite chunked parsing. For the full archive, preselect appropriate LTE files or use sufficient RAM. Drift injection and detection are downstream work and do not alter these partitions.

## Verification

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
