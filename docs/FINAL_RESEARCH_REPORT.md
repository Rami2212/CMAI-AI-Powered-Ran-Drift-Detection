# CMAI: RAN KPI Drift Monitoring with Evidence-Grounded LLM Reporting

**Project research report**  
**Prepared:** 29 November 2026  
**Experiment:** Research v2

## Abstract

This study presents an end-to-end workflow for preparing radio access network (RAN) performance data, monitoring KPI changes, evaluating detector behavior under controlled scenarios, and generating evidence-grounded summaries with a large language model (LLM). The dataset contains 201,600 hourly records covering 100 LTE band-specific sectors and five KPIs. A per-cell, per-KPI adaptive Z-score detector was selected using a chronological validation partition. Its evaluation used 135 controlled KPI-change scenarios and a static reference comparator. An LLM generated 60 evidence-based reports, with deterministic checks and an independent LLM assessment applied to the outputs. The project also provides a daily reporting prototype, a read-only dashboard, reproducible commands, and stored experiment artifacts.

## Research aims

1. Prepare a reproducible hourly KPI dataset from quarter-hour RAN counters.
2. Fit and select an adaptive statistical detector using a time-ordered workflow.
3. Compare adaptive and static reference detection under controlled KPI changes.
4. Generate concise summaries from supplied evidence and evaluate their structured accuracy.
5. Deliver a runnable pipeline for repeatable research experiments.

## Complete research workflow

```mermaid
flowchart TD
    A[Zenodo LTE counter archive] --> B[Validate source and keys]
    B --> C[Aggregate quarter-hour counters to hourly KPIs]
    C --> D[Select sectors using baseline coverage]
    D --> E[Chronological baseline / validation / test splits]
    E --> F[Fit adaptive detector on baseline]
    F --> G[Select threshold and persistence on validation]
    G --> H[Freeze selected configuration]
    H --> I[Detect KPI deviations on retrospective test]
    H --> J[Generate controlled KPI-change scenarios]
    I --> K[Event metrics and alert-burden summaries]
    J --> K
    I --> L[Evidence JSON]
    L --> M[LLM report]
    M --> N[Exact-fact and provenance checks]
    N --> O[Independent-model assessment]
    O --> P[Daily report and dashboard]
    K --> Q[Charts, tables, research report]
    P --> Q
```

### Detection and reporting flow

```mermaid
sequenceDiagram
    participant D as Detector
    participant E as Evidence builder
    participant L as LLM
    participant V as Validators
    participant U as Analyst / dashboard
    D->>E: Alert episodes and KPI observations
    E->>L: Evidence facts with IDs and context
    L->>V: Structured summary and cited evidence IDs
    V->>V: Check exact values, evidence coverage, and provenance
    V->>U: Publishable report records and audit metadata
    U->>U: Review reports alongside detection charts
```

## Dataset and preparation

The source is the LTE counter archive from the [Zenodo RAN performance-management dataset](https://zenodo.org/records/17815388). The prepared dataset covers 31 August through 22 November 2025 in UTC. The source release was aggregated to hourly records for 100 LTE band-specific sectors. Each expected sector-hour is retained in the grid, with missing KPI values left missing.

| Partition | UTC dates | Duration | Rows |
|---|---|---:|---:|
| Baseline | 2025-08-31 to 2025-10-18 | 49 days | 117,600 |
| Validation | 2025-10-19 to 2025-11-01 | 14 days | 33,600 |
| Retrospective test | 2025-11-02 to 2025-11-22 | 21 days | 50,400 |
| **Total** | **2025-08-31 to 2025-11-22** | **84 days** | **201,600** |

The prepared counter set supports five monitored KPIs:

| KPI | Meaning in this study |
|---|---|
| `rb_utilization` | Radio resource block utilization counter |
| `cqi_rank1` | Rank-1 channel quality indicator |
| `dl_data_volume` | Downlink data volume |
| `active_users_dl` | Active downlink users |
| `rrc_users` | RRC user count |

Hourly volume is summed; other selected counters are averaged from valid quarter-hour readings. A minimum of four valid quarter-hour samples is required for an hourly KPI. The prepared set covers the counters available in the source archive, including RRC users. KPI names and source units are preserved. Preparation provenance and quality details are included with the experiment artifacts.

## Detector and selection

The adaptive detector maintains a separate reference for each cell and KPI. For each observation, it calculates a Z-score against accepted observations in the preceding 168-hour grid window. Scoring uses the historical reference for the observation under review. At least 24 historical observations are required. An alert is generated after three consecutive candidate observations.

Parameter selection used validation data only. The search considered Z-score thresholds of 2, 3, and 4, each with persistence values of 3 and 6 hours. The selected configuration was:

| Parameter | Selected value |
|---|---:|
| Reference window | 168 hours |
| Minimum reference observations | 24 |
| Z-score threshold | 3.0 |
| Alert persistence | 3 consecutive hours |

The adaptive method was compared with a static detector that uses each cell-KPI's baseline mean and sample standard deviation throughout the evaluation period.

## Controlled evaluation design

The evaluation generated 135 scenarios: three target KPIs, three perturbation magnitudes (10%, 20%, 30%), three ramp durations (12, 24, 48 hours), and five random seeds. Each scenario applies a gradual, persistent change after a 168-hour warm-up. The tested directions were an increase in RB utilization and decreases in rank-1 CQI and downlink volume. KPI bounds were applied where defined by the observed measurement domain.

An event counts as detected when a qualifying alert episode begins at or after the injected onset. Event precision, recall, and F1 are calculated across observable scenarios. The unmodified test partition also provides a measure of alert activity per observed cell-KPI-day. This is reported as alert burden.

## Results

### Detector comparison

| Method | Event precision | Event recall | Event F1 | Median detection delay | Control alerts | Alerts per cell-KPI-day |
|---|----------------:|-------------:|---------:|---:|---:|---:|
| Adaptive Z-score |           0.774 |        0.763 |    0.768 | 29 hours | 482 | 0.0470 |
| Static reference |           0.725 |        0.713 |    0.719 | 30 hours | 234 | 0.0228 |

In this scenario suite, the adaptive detector recorded higher event precision, recall, and F1 than the static reference. The static reference recorded fewer alerts on the unmodified control partition. Control alert counts are presented as an operational alert-volume measure.

### Scenario sensitivity

The scenario sensitivity figure summarizes event F1 across perturbation magnitudes and ramp durations. Detailed values by target KPI, magnitude, and duration are included in the evaluation results.


### LLM reporting results

The reporting experiment generated 60 summaries from structured evidence: 30 observational snapshots and 30 synthetic scenario snapshots. The generator was `nvidia/nemotron-3.5-lightning:free` through OpenRouter. The experiment records the selected free model and its configuration in the run artifacts.

| Reporting measure |       Result |
|---|-------------:|
| Reports requested / returned |      60 / 60 |
| Reports passing deterministic publication checks |      54 / 60 |
| Reports passing the combined automated display gate |      51 / 60 |
| Exact numeric field accuracy |        1.000 |
| Evidence completeness |        1.000 |
| Mean generation time | 6.66 seconds |
| Independent model assessments returned |      60 / 60 |

The deterministic checks compare structured facts to their supplied evidence and check evidence provenance. The independent assessment used `baidu/ernie-5.5-flash-preview:free`. It estimated narrative numerical correctness at 0.983, completeness at 0.983, and evidence consistency at 0.967. Its corresponding template estimates were 1.000, 0.983, and 1.000. These are automated model assessments. Original prompts, evidence, responses, audit outcomes, and model metadata are retained with each report record.

The selected model is fully identified in the experiment configuration and individual report metadata. The API credential is loaded securely from the local environment.

### Daily monitoring example

The daily prototype produces a report for an available UTC date from the detection output. For 22 November 2025, the revised report summarized 10 selected cell-KPI pairs from 16 flagged pairs and recorded context across 490 observed pairs from 100 cells. The report and its evidence are included with the experiment artifacts.

## Research deliverables

| Stage | Implemented output                                                          |
|---|-----------------------------------------------------------------------------|
| Data preparation | Hourly dataset, chronological partitions, quality report, provenance        |
| Detector | Baseline fitting, validation selection, test alerts, configuration metadata |
| Evaluation | Controlled scenarios, event metrics, stratified results, alert summaries    |
| LLM reporting | LLM generation, evidence-based JSON reports, audit records                  |
| Independent assessment | Structured comparisons of generated and template summaries                  |
| Monitoring | Daily evidence and report generation                                        |
| Visualization | Detector comparison and scenario sensitivity charts                         |
| User interface | Read-only Streamlit dashboard                                               |
| Reproducibility | PowerShell runner, environment record, configuration and file hashes        |

## Conclusion

The completed CMAI workflow links real LTE counter preparation, chronological detector selection, controlled scenario evaluation, evidence-based LLM reporting, and a daily dashboard in one reproducible project. On the designed scenario suite, the adaptive detector achieved event precision 0.774, recall 0.763, and F1 0.768. The LLM component generated 60 reports and applied exact-fact, provenance, and independent-model checks. The resulting software and artifacts provide a concrete foundation for continued RAN monitoring research and repeatable experiments.

## References

1. Lehoczký et al. (2026). *Performance Management Counters from Live 5G, 4G and 2G Radio Access Network*. [Zenodo record 17815388](https://zenodo.org/records/17815388).
2. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., and Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), Article 44. [https://doi.org/10.1145/2523813](https://doi.org/10.1145/2523813).
3. Kryściński, W., McCann, B., Xiong, C., and Socher, R. (2020). Evaluating the Factual Consistency of Abstractive Text Summarization. *EMNLP 2020*. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.750/).
4. OpenRouter. [API documentation](https://openrouter.ai/docs).
