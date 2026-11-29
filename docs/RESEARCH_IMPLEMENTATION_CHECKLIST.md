# CMAI research implementation checklist

Updated 2026-11-29 against the proposal, current source, and data/results/research_v2. [x] means implemented/executed, not accurate enough for deployment. [ ] means outstanding; [~] means provisional.

## Data preparation

- [x] Download and checksum-verify the real Dataset_03 archive; retain provenance.
- [x] Prepare 100 LTE band-specific sectors over 84 days: 201,600 hourly rows.
- [x] Preserve missingness and chronological baseline/validation/test splits: 117,600 / 33,600 / 50,400 rows.
- [x] Select cells using baseline coverage only; retain quality reports and source mappings.
- [x] Reconcile actual KPI mappings in RESEARCH_REPORT.md. Separate UL/DL PRB counters are unavailable; RRC users is an explicit replacement. The original proposal remains a historical plan.

## Training and detection

- [x] Fit and save an unsupervised per-cell/per-KPI baseline.
- [x] Implement causal adaptive Z-scores, minimum-history checks, and persistence.
- [x] Exclude candidate readings from reference statistics while retaining their time slots; missing hours also age the history.
- [x] Search six validation-only settings with a separate development scenario seed.
- [x] Freeze the selected setting: 168-hour history, threshold 3, persistence 3 hours, minimum history 24 observations.
- [x] Run chronological validation and retrospective test detection.
- [x] Implement a fixed training-mean/standard-deviation comparator. This is not an operator-engineering threshold.
- [ ] Optional ARIMA comparator: excluded from the selected two-method experiment.

## Synthetic evaluation

- [x] Create 135 scenarios: three target KPIs, 10/20/30% magnitudes, 12/24/48-hour ramps, five seeds.
- [x] Save event ground truth; exclude two unobservable cases from scored denominators.
- [x] Match alert episodes one-to-one; pre-onset continuing alerts cannot match, and duplicate episodes remain unmatched.
- [x] Calculate precision, recall, F1, delay, execution time, control alert burden, and daily flagged-cell counts.
- [x] Analyse KPI, magnitude, duration, baseline load/traffic variability, and onset time/day type.
- [x] Export PNG/SVG comparison and sensitivity figures.
- [x] Report limited results honestly: adaptive precision 22.4%, recall 32.3%, F1 0.265; static F1 0.219.
- [~] Confirmatory validity: earlier test results were viewed. This experiment is retrospective; independent data is needed for confirmation.

## LLM reporting

- [x] Integrate OpenRouter after detection; load the key from .env without exposing it.
- [x] Record the authorized model change: Gemma's free provider was rate-limited; generation used free NVIDIA Nemotron 3.5 Lightning.
- [x] Generate and preserve 60 responses: 30 observational-unflagged and 30 synthetic-degraded cell snapshots.
- [x] Audit exact facts, numerical fields, coverage, cause wording, and observational/synthetic provenance; preserve rejected responses.
- [x] Record the post-hoc provenance-screen change and initial audits without regenerating mistakes to improve scores.
- [x] Compare all 60 narratives and templates using an independent free Baidu ERNIE model; retain claim quotes, support judgments, and model-based metric estimates.
- [x] Retain 41 reports passing the combined automated display gate. Automated approval is not expert-confirmed accuracy.
- [x] Generate a day-level report with top-ten evidence and independent review. Preserve the failed first attempt and accepted revision-2 report for 2025-11-22 separately.
- [~] Reporting coverage: all 30 degraded reporting samples target RB utilization; these are cell snapshots in daily windows, not 60 independent full-network daily reports.
- [ ] Human/expert prose annotation: worksheet provided. Model judgments are estimates and missed errors found by deterministic checks.

## Prototype and write-up

- [x] Build a read-only Streamlit dashboard with KPI plots, alerts, experiment metrics, and filtered reports.
- [x] Provide a PowerShell research runner and individual stage commands.
- [x] Save environment versions, configuration/source hashes, outputs, and dependency versions.
- [x] Write an artifact-backed research report with focused related work, methods, results, proposal deviations, and limitations.
- [x] Pass nine regression tests and smoke-test dashboard interactions.
- [~] Literature review/novelty: focused background and citations supplied; exhaustive RAN-domain novelty assessment remains unestablished.
- [ ] Operational expert validation and live-network production deployment: outside this historical-data prototype.

## Completion statement

The end-to-end research software and automated experiments are implemented and executed. Human-confirmed reporting reliability, real-failure detection accuracy, and independent confirmatory validity remain unestablished. The results do not establish production readiness or academic validation.
