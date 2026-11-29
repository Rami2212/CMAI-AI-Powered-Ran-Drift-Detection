# CMAI: RAN KPI change monitoring and evidence-grounded reporting

Research implementation and retrospective experimental report. Generated from `data/results/research_v2`; date: 2026-11-29. This is a reproducible project report, not a claim of peer-reviewed novelty or an operationally validated failure detector.

## Abstract

CMAI combines cell-specific statistical monitoring with an LLM reporting layer. A real LTE measurement archive supplies 201,600 hourly cell-time rows for 100 band-specific sectors. Baseline fitting uses 49 days, parameter selection uses the next 14 days, and a retrospective evaluation uses the final 21 days. Gradual KPI perturbations provide synthetic event labels; operational failure labels are unavailable. Adaptive and static reference detectors are compared under the same threshold and persistence settings. An OpenRouter reporting interface accepts structured evidence and rejects altered facts. The tables below are generated from the current experiment; earlier experiment outputs are retained separately. The study supports bounded conclusions about this scenario design and software implementation, rather than real-world fault diagnosis.

## Research questions and related work

RQ1 asks how a cell-specific adaptive reference compares with a fixed training reference. RQ2 examines sensitivity to perturbation size, ramp duration, load, time of onset, and traffic variability. RQ3 asks whether an LLM can preserve structured evidence while producing readable summaries.

Concept-drift literature distinguishes changes in learned input/target relationships from broader distribution changes [2]. This project monitors unlabeled KPI deviations, so it does not establish supervised concept drift. Summarization research shows that readability alone cannot establish factual consistency and motivates explicit source-evidence checks and human verification [3]. The contribution here is an integrated, reproducible research prototype; neither rolling Z-scores nor LLM summarization is claimed as a new algorithm. This focused review does not establish priority over all RAN monitoring literature.

## Data and preparation

The dataset source is the operational network counter release by Lehoczký and colleagues [1]. The local checksum-verified Dataset_03 archive is preserved, and provenance identifies source members and transformations. Preparation reads 16,798,066 LTE source rows, constructs band-specific sector identities, aggregates valid quarter-hour measurements, and selects cells using baseline coverage only. Four valid samples are required for an hourly KPI. Missing observations remain missing; no interpolation or imputation is used in the real-data export. Of 201,600 grid rows, 197,966 contain all five KPIs.

The observed schema is RB utilization, rank-1 CQI, downlink volume, active downlink users, and RRC users. The proposal's separate UL/DL PRB counters are unavailable. RRC users is a disclosed substitute, not an inferred UL counter. Units are preserved: RB utilization is not assumed to be a percentage, and rank-1 CQI is not an all-rank average. Volume is summed; other selected counters are averaged hourly. These changes supersede the proposal's provisional KPI table.

| Partition | Dates UTC | Days | Rows |
| --- | --- | ---: | ---: |
| Baseline | 2025-08-31–2025-10-18 | 49 | 117,600 |
| Validation | 2025-10-19–2025-11-01 | 14 | 33,600 |
| Retrospective test | 2025-11-02–2025-11-22 | 21 | 50,400 |

## Detection and parameter selection

The adaptive detector scores each observed KPI against past, accepted observations in a 168-hour grid window. The scored observation is excluded from its own reference. Missing and candidate hours occupy window slots but do not contribute values; this prevents them from extending the nominal history beyond seven days. At least 24 accepted observations are required. Zero-variance or insufficient-history references are not scored. Consecutive candidate observations create a qualifying alert after the configured persistence, with missing or noncandidate observations resetting persistence. Static detection uses the baseline-period mean and sample standard deviation throughout the test series; it is a fixed statistical comparator, not an operator-defined engineering threshold. Both methods use the selected threshold and persistence. Optional ARIMA was excluded from this experiment.

The predeclared grid considered thresholds 2, 3, and 4 and persistence values 3 and 6 hours. The validation-only suite used 27 cases with seed 101, a 48-hour onset warmup, the same three target KPIs, and all proposed magnitudes/durations. Selection maximized validation synthetic event F1, breaking ties by lower untouched-validation alert burden. The selected threshold is **3.0** and persistence is **3 hours**. The full table is `validation_search.csv`. This is a small development suite and does not independently establish a globally optimal detector. Selection took 398.1 seconds on the recorded local environment.

## Synthetic evaluation and metrics

The final suite comprises 135 cases: three target KPIs × three relative magnitudes (10/20/30% of the training mean) × three ramps (12/24/48 hours) × five seeds. Perturbations increase RB utilization, decrease rank-1 CQI, and decrease downlink volume. Values are bounded below by zero and CQI above by 15; no unsupported percentage upper bound is imposed on RB values. After the ramp, the perturbation remains until the scenario ends. Other KPI columns are unchanged. Cases without observed affected target readings are excluded from scored-event denominators.

An alert episode starts when its alert flag changes from false to true. One episode beginning at or after injection onset and before the scenario ends can match the injected event. A pre-existing episode continuing across onset cannot match it. The first matching start determines delay; every other episode is unmatched. Precision is TP/(TP+unmatched episodes), recall is TP/(TP+FN), and F1 is 2TP/(2TP+unmatched episodes+FN). Duplicate post-onset episodes are therefore penalized. A long matching interval can admit unrelated later changes; this is a stated limitation. The unmodified control is unlabeled, so its alert count is an operational burden measure, not a verified false-positive count.

| Method | TP | FN | Unmatched alerts | Precision | Recall | F1 | Median delay (h) | Control alerts / cell-KPI-day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adaptive | 43 | 90 | 149 | 0.224 | 0.323 | 0.265 | 29.0 | 0.047 |
| static | 39 | 94 | 184 | 0.175 | 0.293 | 0.219 | 30.0 | 0.023 |

The final evaluation took 182.6 seconds, including scenario generation and both detectors; this is not a detector-only throughput benchmark. `stratified_metrics.csv` groups results by KPI, magnitude, and duration. `contextual_metrics.csv` groups results by training-period user-load tertiles, training-period downlink-volume coefficient-of-variation tertiles, UTC onset-hour band, and weekday/weekend. Variability is a proxy, not a measured noise component; onset grouping does not remove seasonality. Daily flagged-cell tables describe control alert burden. Reused cell histories and synthetic seeds are dependent samples; no independent-event significance claim is made.

## LLM reporting and evaluation

The reporting layer uses the `.env` model identifier through OpenRouter; its default is `google/gemma-4-31b-it:free` [4]. It requests temperature 0.1, a 4,096-token output cap, JSON output, and disabled reasoning. No LLM fine-tuning or RAG is used. The API key is read at runtime and excluded from results and source control. Model identity, API response identifier, usage metadata, input evidence, raw response, and request timing are retained for audit. API failures and rejected reports are retained rather than silently replaced with template outputs.

The 60-case reporting study samples 30 detector-unflagged observed cell snapshots and the first 30 observable synthetic-degraded snapshots, within daily UTC windows. The deterministic selection means all 30 degraded reporting samples target RB utilization; the reporting sample does not cover all three degraded KPI types. They are bounded cell-level evidence reports, not 60 independent full-network daily summaries. The separate daily-monitor command aggregates every available cell/KPI for a requested day, retains full local evidence, and sends the top ten pairs ranked by alert hours. Training means are explicitly distinguished from rolling detection references. Structured facts must exactly match the evidence and include their evidence IDs. A deterministic template provides a comparator; a cause-claim pattern screen blocks some unsupported wording but is not a general factuality judge.

Recorded response models: nvidia/nemotron-3.5-lightning:free. The user authorized a free alternative because Gemma's free Google AI Studio provider returned upstream rate limits and HTTP 503/504 errors. This is a disclosed deviation from the proposal's Gemma selection; these results must not be attributed to Gemma.

The run requested 60 evidence reports: 60 returned parsed JSON, 44 passed the automated publication checks, and 0 failed. Mean request wall time was 6.66 seconds (including retries). Structured numerical-field accuracy among parsed responses was 1.000; evidence completeness was 1.000. These are narrow structured-output measures, not validated prose factuality scores. Human review is incomplete.

The initial gate checked structured facts and a cause-claim screen. After inspection identified observational data being called simulated, a post-hoc provenance screen was added and the saved responses were re-audited without regeneration. Initial audits remain in each record. One report altered a cell identifier; a numeric-only score missed that error. Provenance-screen flags occur in 26.7% of responses. This safety change is not a preregistered study outcome. A clearer observational prompt was subsequently tested separately for the daily-monitor prototype; its revised output is not substituted into the 60-report experiment.

An independent free OpenRouter model (`baidu/ernie-5.5-flash-preview:free`) returned 60/60 schema-valid assessments, comparing each generated narrative and its template to the evidence. Its estimates for LLM narratives were: numerical correctness 0.983, completeness 0.983, evidence consistency 0.967, and unsupported claims 0.020 across 100 extracted claims. Template estimates were numerical correctness 1.000, completeness 0.983, evidence consistency 1.000, and unsupported claims 0.000. These are machine estimates, not human ground truth; extracted claims may omit factual assertions or group several assertions together. The independent judge missed some source-provenance errors caught by the deterministic screen, so its unsupported-claim rate must not be presented as an established hallucination rate. The combined automated display gate passed 41 reports.

The proposal's reporting metrics now have an automated implementation and measured results, with the stated restrictions. For stronger validation, complete `reports/human_review.csv` by independently checking each narrative sentence against input evidence, marking numerical mistakes, omissions, and unsupported claims. Prefer blinded, independently double-rated assessment with disagreements adjudicated; report agreement and the annotation rubric. Human-confirmed reporting reliability remains unestablished. The generated report count alone cannot establish reliability.

## Interpretation and limitations

The table answers RQ1 for this retrospective synthetic setup; superiority cannot be assumed from recall alone and should be assessed with precision, F1, delay, and alert burden together. The stratified tables support exploratory RQ2 analysis but small cells within groups and reused histories limit generalization. RQ3 has structured-output measurements and independent-model narrative estimates; human-confirmed prose reliability remains unestablished. No positive operational deployment claim follows from these experiments.

Earlier test results were inspected before this revision. Although the new grid uses validation data only, the study must remain labeled retrospective; a new time period or independent dataset is needed for an untouched confirmatory test. Historical normal/control observations may contain real anomalies, and synthetic changes may not represent true failures. Cell selection favors baseline completeness. Daily seasonality is not explicitly modeled. The short validation suite, shared comparator settings, zero-variance handling, small report samples, variable free-provider availability, and missing expert labels constrain conclusions. The monitoring UI is a historical-data prototype; live ingestion, access control, and production scheduling are outside this implemented prototype.

## Reproducibility and deliverables

Run `scripts/run_research.ps1` from PowerShell after installing requirements. The script selects settings, preserves them, runs detection and synthetic evaluation, generates/resumes the reporting study and independent-model assessment, exports figures, and regenerates this report. Use a new output directory for an independent rerun; the existing directory resumes saved stages. Launch the Streamlit dashboard or run the daily-monitor command as documented in the README. Configuration/source hashes and environment versions accompany the experiment; raw and processed data should be preserved separately from Git. Nine regression tests cover the current preparation and key detector, event-matching, denominator, and evidence-validation behavior.

The implemented deliverables are data preparation, unsupervised fitting and detection, validation selection, controlled synthetic evaluation, evidence-grounded OpenRouter reporting, automated structured-output auditing, a human-review worksheet, daily report generation, and a read-only dashboard. Remaining scientific work comprises human report annotation, broader domain literature/novelty assessment, expert operational validation, and an independent confirmatory test.

## References

1. Lehoczký et al. (2026). Performance Management Counters from Live 5G, 4G and 2G Radio Access Network. Zenodo, DOI [10.5281/zenodo.17815388](https://zenodo.org/records/17815388). CC BY 4.0. Related data descriptor: [10.1038/s41597-026-07723-0](https://doi.org/10.1038/s41597-026-07723-0).
2. Gama, Žliobaitė, Bifet, Pechenizkiy, and Bouchachia (2014). A survey on concept drift adaptation. ACM Computing Surveys 46(4), Article 44. [10.1145/2523813](https://doi.org/10.1145/2523813).
3. Kryściński, McCann, Xiong, and Socher (2020). Evaluating the Factual Consistency of Abstractive Text Summarization. EMNLP, 9332–9346. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.750/).
4. OpenRouter. [Gemma 4 31B free model](https://openrouter.ai/google/gemma-4-31b-it:free) and [structured-output documentation](https://github.com/OpenRouterTeam/docs/blob/main/guides/features/structured-outputs.mdx), accessed 2026-11-29. Provider behavior and availability may change.
