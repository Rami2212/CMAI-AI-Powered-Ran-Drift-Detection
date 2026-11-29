# CMAI: RAN KPI data preparation

## Complete research prototype

The proposal is in `docs/CMAI_Research_Proposal.docx`. The implementation checklist and artifact-backed research report are in `docs/RESEARCH_IMPLEMENTATION_CHECKLIST.md` and `docs/RESEARCH_REPORT.md`.

From the repository root in PowerShell, with the real prepared dataset already present:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\scripts\run_research.ps1
```

This runs validation-only parameter selection, freezes the selected settings, runs retrospective test detection and labeled synthetic evaluation, generates/resumes 60 OpenRouter reports and independent-model narrative assessments, exports figures, and writes the research report. Results are saved under `data/results/research_v2`. Use `-Output data/results/research_v3` for an independent new run, or `-SkipLlm` for local-only experiments. Existing completed stages are reused; do not edit code or inputs and silently reuse the same experiment folder. `requirements-lock.txt` records the installed environment for reproducibility.

Create a local `.env` (already ignored by Git), using your own key:

```dotenv
OPENROUTER_API_KEY=your_key_here
OPENROUTER_MODEL=google/gemma-4-31b-it:free
```

The LLM sits **after detection**. It receives evidence JSON and writes reports; it does not train the detector, assign drift ground truth, calculate detection metrics, or establish root causes. Reports undergo exact structured-fact checks, a provenance/cause screen, and an independent model's narrative assessment before being displayed. Raw outputs and errors are retained separately. Provider/network failures can be retried by rerunning the reporting command. Human prose verification is recommended using `reports/human_review.csv`; automated field checks and model judgments do not establish a verified hallucination rate.

For the recorded experiment, Gemma was upstream-rate-limited. With user authorization, generation used the free `nvidia/nemotron-3.5-lightning:free` model and independent assessment used `baidu/ernie-5.5-flash-preview:free`. The override is saved in the experiment's `reporting_config.json`; the `.env` key/model settings are preserved. For a new run with the same free alternative, use `-Model nvidia/nemotron-3.5-lightning:free` with `run_research.ps1`. The original 60 responses are retained, including mistakes; the final display gate passes 41 of them.

Run individual stages or open the monitoring dashboard:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m cmai.research --output data/results/research_v2
.\.venv\Scripts\python.exe -m cmai.reporting --root data/results/research_v2 --count 60
.\.venv\Scripts\python.exe -m cmai.report_review --root data/results/research_v2
.\.venv\Scripts\python.exe -m cmai.monitor --root data/results/research_v2 --date 2025-11-22
.\.venv\Scripts\python.exe -m cmai.plots --root data/results/research_v2
.\.venv\Scripts\python.exe -m cmai.writeup --root data/results/research_v2
.\.venv\Scripts\python.exe -m streamlit run src/cmai/dashboard.py
```

The daily-monitor command summarizes an available UTC day from saved detector outputs. Full evidence stays local; the top ten cell/KPI pairs by alert hours are sent to the configured OpenRouter model and independently assessed. Add `--revision 2` (or a new revision number) to preserve an earlier attempt. A validated revision-2 daily report for 2025-11-22 is saved in the recorded experiment. It does not ingest a live network feed. The 60-report study uses selected cell snapshots within daily windows; its degraded samples cover RB utilization only, a documented sampling limitation. Earlier test results were already inspected, so the new evaluation is retrospective; a new independent time period is required for confirmatory validation. The original observational control is unlabeled, and its alerts must not be described as verified false positives.

Prepares LTE measurements for cell-specific drift detection: up to 100 cells, 84 days, hourly aggregation, and chronological 49/14/21-day baseline/validation/test partitions.

## Actual research dataset (Dataset_03)

The `demo.csv` file and every `demo*` output are synthetic software checks. **Use `data/processed/final/dataset.parquet` or `dataset.csv` for the real-data export.** These files are created only by the real-data command below; they are never generated from demo observations.

After the environment setup below, download and prepare the actual source:

```powershell
.\.venv\Scripts\python.exe -u scripts/download_dataset.py
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -u -m cmai.real_dataset
```

The downloader uses resumable HTTP ranges and validates the complete 709 MB ZIP against Zenodo's published MD5. It writes `data/raw/Dataset_03.verified.zip`. The preparation command reads the LTE 700/800/1800 MHz members directly from that archive; it does not extract arbitrary ZIP paths. Interrupted aggregation can reuse hashed staging files under `data/interim/dataset03`. To run another complete export, choose `--output data/processed/final02`.

Source: [Lehoczky et al., Dataset DOI 10.5281/zenodo.17815388](https://doi.org/10.5281/zenodo.17815388), [Data Descriptor](https://doi.org/10.1038/s41597-026-07723-0), CC BY 4.0. Cite both in research using the prepared data. Transformations are recorded in `provenance.json`.

The actual archive differs from the proposed five KPI names. The export preserves these source counter meanings:

| Output KPI | Source column | Hourly rule |
| --- | --- | --- |
| rb_utilization | 4G RB utilization | Mean |
| cqi_rank1 | 4G CQI rank 1 | Mean |
| dl_data_volume | 4G data volume DL | Sum |
| active_users_dl | 4G active users DL | Mean |
| rrc_users | 4G RRC users | Mean |

The source does not supply separate UL and DL PRB columns. RRC users is an explicit available-counter replacement, not a fabricated UL PRB measurement. CQI rank 1 is not presented as an all-rank weighted CQI. Numeric units are retained without rescaling; RB values are not assumed to be percentages. Update the research proposal to reflect this measured schema. Final row counts and coverage are in `quality_report.json`.

Cell identity includes baseband, frequency band, base station and sector. Source timestamps are UTC. Four valid 15-minute observations are required per KPI/hour; invalid values and gaps stay missing with flags. **The real-data export performs no imputation and injects no synthetic drift.** Zero values remain valid. Cell ranking uses baseline coverage only. Missing test observations do not affect cell selection.

Outputs include combined `dataset.csv`/`dataset.parquet`, individual baseline/validation/test CSV and Parquet files, selected_cells.csv, config.json, quality_report.json and provenance.json. The combined file retains a split column; train only on baseline. This is a prepared observational dataset, not a labeled failure/drift benchmark.

### Verified local export

The real export at `data/processed/final` was generated from 16,798,066 LTE source rows in the checksum-verified archive. It contains 100 cells selected from 820 baseline-eligible candidates and 201,600 hourly grid rows. Of these, 197,966 have all five KPIs present; 3,634 have at least one missing KPI (including the partial first source day). No missing value was filled.

| Partition | UTC dates, inclusive | Rows |
| --- | --- | --- |
| Baseline | 2025-08-31 through 2025-10-18 | 117,600 |
| Validation | 2025-10-19 through 2025-11-01 | 33,600 |
| Test | 2025-11-02 through 2025-11-22 | 50,400 |

Verified unique cell/hour keys, 2,016 hourly grid rows per cell, chronological split boundaries and no imputed values. Raw and processed data are ignored by Git, so preserve or separately share the data directory when moving the project.

### Training export

For the proposed unsupervised adaptive detector, use `data/processed/training/training.parquet` (or `training.csv`). This is the 49-day baseline only: 117,600 hourly rows from the 100 selected band-specific sectors, with KPI missingness flags preserved. `training_manifest.json` records the date range, KPI missingness and file hashes. The detector fits each cell/KPI baseline from this partition; validation is for parameter tuning and test is held out for evaluation. There is deliberately no anomaly label column because this observational baseline has no verified anomaly labels.

Run the current baseline training and chronological detector pipeline from PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m cmai.detector --train-only --output data/models/adaptive_zscore_v1
```

This fit-only command writes `model.json` and `training_summary.json`. To continue through validation and held-out test detection, use a separate empty output folder:

```powershell
.\.venv\Scripts\python.exe -m cmai.detector --output data/results/run02
```

The default config is `configs/detector.json`: 168-hour adaptive history, absolute Z threshold 2, 3 consecutive observations, and at least 24 past observations before scoring. The command fits per-cell/per-KPI baseline profiles, processes validation, then test while carrying history forward. It writes `model.json`, `validation_alerts.parquet`, `test_alerts.parquet` and `summary.json`. Edit the config and use a new output directory for another run. Validation alert counts are diagnostics; the operational data has no verified drift labels.

### Labeled synthetic evaluation

Create controlled held-out evaluation cases and score both the adaptive rolling detector and a static two-standard-deviation baseline:

```powershell
.\.venv\Scripts\python.exe -m cmai.evaluation --output data/results/evaluation01
```

The command injects increasing RB utilization, decreasing rank-1 CQI and decreasing downlink volume into copies of test cell series. It covers 10/20/30% changes, 12/24/48-hour ramps and five seeds (135 cases); context KPIs remain unchanged. Outputs include `synthetic_scenarios.parquet`, event-level `ground_truth.csv`/`.parquet`, alert series, untouched normal-control alerts and `evaluation_summary.json`. Scenarios with no observed target KPI readings are excluded from recall and counted separately. These are synthetic KPI perturbations, not verified real failures. Threshold and scenario design are configurable in `configs/detector.json` and `configs/evaluation.json`.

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

1. For the verified Dataset_03 route, use the downloader and `cmai.real_dataset` commands above. For another compatible source, obtain its CSV files and preserve the original measurements.
2. Inspect a CSV with `python -m cmai.prepare inspect --input path/to/file.csv --delimiter ","` using your environment's Python.
3. Copy `configs/preparation.json` to `configs/local.json`. Map timestamp, cell, technology and KPI source columns, delimiter, technology value and source timezone. Set technology_column to null only for inputs already restricted to LTE. Set timestamp_format for ambiguous dates (for example `%d/%m/%Y %H:%M`). Offset-aware inputs retain their offsets; naive timestamps use the configured timezone; outputs use UTC.
4. Verify units and aggregation. The generic preparation defaults assume percentage PRB utilization (0–100), CQI (0–15), interval data volume summed hourly, and mean active users. These defaults are not the verified Dataset_03 schema; its actual mapping is documented above and implemented in `cmai.real_dataset`. Cumulative counters need reset-aware differencing upstream. Long-form tables need pivoting upstream. Weighted ratios require their numerator/denominator counters upstream.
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
