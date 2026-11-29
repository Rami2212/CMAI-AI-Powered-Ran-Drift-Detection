"""Create labeled synthetic drift cases and evaluate adaptive/static detectors."""
import argparse
from collections import deque
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cmai.detector import detect_partition, fit, read_config


BOUNDS = {"rb_utilization": (0.0, None), "cqi_rank1": (0.0, 15.0), "dl_data_volume": (0.0, None)}


def alert_event_count(frame, column, before=None):
    total = 0
    for _, group in frame.groupby("cell_id", sort=False):
        values = group[column].fillna(False).to_numpy(dtype=bool)
        times = pd.to_datetime(group.timestamp, utc=True)
        if before is not None:
            values = values[times.lt(before).to_numpy()]
        total += int(np.sum(values & ~np.r_[False, values[:-1]]))
    return total


def static_detect(frame, model, cfg):
    frame = frame.sort_values(["cell_id", "timestamp"]).copy()
    event_counts = {k: 0 for k in cfg["kpis"]}
    alert_counts = {k: 0 for k in cfg["kpis"]}
    for kpi in cfg["kpis"]:
        frame[kpi + "__static_zscore"] = np.nan
        frame[kpi + "__static_candidate"] = False
        frame[kpi + "__static_alert"] = False
        for cell, indexes in frame.groupby("cell_id", sort=False).groups.items():
            profile = model["profiles"].get(f"{cell}::{kpi}", {})
            mean, std = profile.get("mean"), profile.get("std")
            if mean is None or std is None or std <= 1e-12:
                continue
            streak = 0
            for idx in indexes:
                value = frame.at[idx, kpi]
                if pd.isna(value):
                    streak = 0
                    continue
                z = (float(value) - mean) / std
                candidate = abs(z) >= cfg["z_threshold"]
                frame.at[idx, kpi + "__static_zscore"] = z
                frame.at[idx, kpi + "__static_candidate"] = candidate
                if candidate:
                    streak += 1
                    if streak == cfg["persistence_hours"]:
                        event_counts[kpi] += 1
                    if streak >= cfg["persistence_hours"]:
                        frame.at[idx, kpi + "__static_alert"] = True
                        alert_counts[kpi] += 1
                else:
                    streak = 0
    return frame, {"alert_events_by_kpi": event_counts, "alert_events_total": sum(event_counts.values()),
                   "alert_points_by_kpi": alert_counts}


def make_scenarios(training, validation, test, model, detector_cfg, eval_cfg):
    directions = eval_cfg["drift_directions"]
    kpis = list(directions)
    cells = sorted(set(training.cell_id.astype(str)))
    if not set(kpis).issubset(detector_cfg["kpis"]):
        raise ValueError("Every drift KPI must also be configured for detection")
    cases, labels, outcomes = [], [], []
    combos = [(k, d, m, dur, seed) for k, d in directions.items()
              for m in eval_cfg["magnitudes_percent"] for dur in eval_cfg["ramp_durations_hours"]
              for seed in eval_cfg["seeds"]]
    test = test.sort_values(["cell_id", "timestamp"])
    validation = validation.sort_values(["cell_id", "timestamp"])
    for n, (kpi, direction, magnitude, duration, seed) in enumerate(combos):
        cell = cells[(n * 37 + seed) % len(cells)]
        original = test.loc[test.cell_id.eq(cell)].copy().reset_index(drop=True)
        if len(original) <= eval_cfg["warmup_hours"] + duration:
            raise ValueError(f"Insufficient test hours for {cell}")
        baseline_mean = model["profiles"][f"{cell}::{kpi}"]["mean"]
        if baseline_mean is None or baseline_mean <= 0:
            raise ValueError(f"No positive baseline scale for {cell}/{kpi}")
        rng = np.random.default_rng(seed + n * 1009)
        onset = int(rng.integers(eval_cfg["warmup_hours"], len(original) - duration + 1))
        delta = baseline_mean * magnitude / 100.0
        lo, hi = BOUNDS[kpi]
        observed_hours = 0
        for pos in range(onset, len(original)):
            value = original.at[pos, kpi]
            if pd.isna(value):
                continue
            fraction = min((pos - onset + 1) / duration, 1.0)
            signed = delta if direction == "increase" else -delta
            changed = float(value) + signed * fraction
            changed = max(lo, changed)
            if hi is not None:
                changed = min(hi, changed)
            original.at[pos, kpi] = changed
            observed_hours += 1
        scenario_id = f"S{n + 1:03d}"
        event_start = original.at[onset, "timestamp"]
        label = {"scenario_id": scenario_id, "seed": seed, "cell_id": cell, "target_kpi": kpi,
                 "direction": direction, "magnitude_percent_of_baseline_mean": magnitude,
                 "ramp_duration_hours": duration, "event_start_utc": event_start.isoformat(),
                 "ramp_end_exclusive_utc": (event_start + pd.Timedelta(duration, unit="h")).isoformat(),
                 "affected_end_exclusive_utc": (original.timestamp.iloc[-1] + pd.Timedelta(1, unit="h")).isoformat(),
                 "observed_affected_hours": observed_hours,
                 "status": "labeled_synthetic_test_scenario" if observed_hours else "unobservable_missing_test_data"}
        labels.append(label)
        original["scenario_id"] = scenario_id
        original["target_kpi"] = kpi
        original["synthetic_drift"] = False
        original.loc[onset:, "synthetic_drift"] = original.loc[onset:, kpi].notna()
        cases.append(original)
        cell_val = validation.loc[validation.cell_id.eq(cell)].copy()
        cell_model = {**model, "initial_history": {cell: model["initial_history"][cell]}}
        state = {cell: {name: deque(vals, maxlen=detector_cfg["window_hours"])
                        for name, vals in model["initial_history"][cell].items()}}
        streaks = {(cell, name): 0 for name in detector_cfg["kpis"]}
        _, _ = detect_partition(cell_val, cell_model, state, streaks, detector_cfg)
        detected, adaptive_stats = detect_partition(original, cell_model, state, streaks, detector_cfg)
        static, static_stats = static_detect(original, cell_model, detector_cfg)
        labels[-1]["adaptive_first_alert_utc"] = first_alert(detected, kpi + "__alert", event_start)
        labels[-1]["adaptive_hit"] = labels[-1]["adaptive_first_alert_utc"] is not None
        labels[-1]["static_first_alert_utc"] = first_alert(static, kpi + "__static_alert", event_start)
        labels[-1]["static_hit"] = labels[-1]["static_first_alert_utc"] is not None
        for method, result, alert_col in (("adaptive", detected, kpi + "__alert"),
                                          ("static", static, kpi + "__static_alert")):
            when = labels[-1][method + "_first_alert_utc"]
            labels[-1][method + "_delay_hours"] = ((pd.Timestamp(when) - event_start).total_seconds() / 3600
                                                     if when else None)
            labels[-1][method + "_pre_event_false_alerts"] = alert_event_count(result, alert_col, event_start)
            all_events = alert_event_count(result, alert_col)
            labels[-1][method + "_unmatched_alert_events"] = all_events - int(labels[-1][method + "_hit"])
        # Keep one scenario series per selected cell with its ground-truth record.
        result = detected[["cell_id", "timestamp", *detector_cfg["kpis"], "scenario_id", "target_kpi", "synthetic_drift"]].copy()
        for name in detector_cfg["kpis"]:
            result[name + "__zscore"] = detected[name + "__zscore"]
            result[name + "__candidate"] = detected[name + "__candidate"]
            result[name + "__alert"] = detected[name + "__alert"]
            result[name + "__static_zscore"] = static[name + "__static_zscore"]
            result[name + "__static_candidate"] = static[name + "__static_candidate"]
            result[name + "__static_alert"] = static[name + "__static_alert"]
        outcomes.append(result)
        if (n + 1) % 25 == 0:
            print(f"Evaluated {n + 1}/{len(combos)} drift scenarios", flush=True)
    return pd.concat(cases, ignore_index=True), pd.DataFrame(labels), pd.concat(outcomes, ignore_index=True)


def first_alert(frame, column, event_start):
    values = frame[column].fillna(False).astype(bool)
    starts = values & ~values.shift(fill_value=False)
    found = frame.loc[starts & frame.timestamp.ge(event_start), "timestamp"]
    return found.iloc[0].isoformat() if len(found) else None


def summarize(labels, control, detector_cfg):
    stats = {}
    eligible = labels.loc[labels.status.eq("labeled_synthetic_test_scenario")]
    for method in ("adaptive", "static"):
        hit = eligible[method + "_hit"].astype(bool)
        pre_fps = int(eligible[method + "_pre_event_false_alerts"].sum())
        tp, fn = int(hit.sum()), int((~hit).sum())
        fp = int(eligible[method + "_unmatched_alert_events"].sum()) if method + "_unmatched_alert_events" in eligible else pre_fps
        delays = eligible.loc[hit, method + "_delay_hours"].dropna()
        col = "__alert" if method == "adaptive" else "__static_alert"
        event_total = 0
        exposure_hours = 0
        per_kpi = {}
        for kpi in detector_cfg["kpis"]:
            event_total += alert_event_count(control, kpi + col)
            exposure_hours += int(control[kpi].notna().sum())
            per_kpi[kpi] = alert_event_count(control, kpi + col)
        # Precision/recall refer to injected events; control false alarms are reported separately.
        stats[method] = {"injected_events": len(eligible),
                         "unobservable_scenarios_excluded": int(len(labels) - len(eligible)),
                         "true_positive_events": tp, "missed_events": fn,
                         "pre_event_false_alert_events": pre_fps,
                         "unmatched_alert_events": fp,
                         "event_recall": tp / len(eligible) if len(eligible) else None,
                         "event_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                         "event_precision_in_injected_cases": tp / (tp + fp) if tp + fp else None,
                         "median_detection_delay_hours": float(delays.median()) if len(delays) else None,
                         "normal_control_alert_events_by_kpi": per_kpi,
                         "normal_control_alert_events_total": event_total,
                         "normal_control_observed_cell_kpi_days": exposure_hours / 24,
                         "normal_control_alert_events_per_cell_kpi_day": event_total / (exposure_hours / 24)
                         if exposure_hours else None}
    return stats


def run(training_path, validation_path, test_path, detector_config, evaluation_config, output_path):
    started = time.perf_counter()
    output = Path(output_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; select a new run directory")
    dc = read_config(detector_config)
    ec = json.loads(Path(evaluation_config).read_text(encoding="utf-8"))
    training, validation, test = (pd.read_parquet(p) for p in (training_path, validation_path, test_path))
    model = fit(training, dc)
    # Clean, unlabeled test control is processed once with the same causal validation warm-up.
    control_state = {c: {k: deque(v, maxlen=dc["window_hours"]) for k, v in ks.items()}
                     for c, ks in model["initial_history"].items()}
    control_streaks = {(c, k): 0 for c in control_state for k in dc["kpis"]}
    _, val_stats = detect_partition(validation, model, control_state, control_streaks, dc)
    adaptive_control, _ = detect_partition(test, model, control_state, control_streaks, dc)
    static_control, _ = static_detect(test, model, dc)
    # Put both methods' control alerts in one reusable file.
    control = adaptive_control.copy()
    for k in dc["kpis"]:
        for suffix in ("static_zscore", "static_candidate", "static_alert"):
            control[k + "__" + suffix] = static_control[k + "__" + suffix]
    print("Creating and scoring synthetic held-out scenarios...", flush=True)
    scenarios, labels, alerts = make_scenarios(training, validation, test, model, dc, ec)
    metrics = summarize(labels, control, dc)
    output.mkdir(parents=True, exist_ok=True)
    scenarios.to_parquet(output / "synthetic_scenarios.parquet", index=False)
    labels.to_csv(output / "ground_truth.csv", index=False)
    labels.to_parquet(output / "ground_truth.parquet", index=False)
    alerts.to_parquet(output / "scenario_alerts.parquet", index=False)
    control.to_parquet(output / "normal_control_alerts.parquet", index=False)
    strata = []
    for fields in (["target_kpi"], ["magnitude_percent_of_baseline_mean"], ["ramp_duration_hours"]):
        for key, group in labels.groupby(fields):
            eligible = group.loc[group.status.eq("labeled_synthetic_test_scenario")]
            for method in ("adaptive", "static"):
                strata.append({"dimension": fields[0], "value": str(key), "method": method,
                               "events": len(eligible), "recall": float(eligible[method + "_hit"].mean()),
                               "median_delay_hours": float(eligible[method + "_delay_hours"].median())})
    pd.DataFrame(strata).to_csv(output / "stratified_metrics.csv", index=False)
    daily = control.assign(date=control.timestamp.dt.date)
    for method, suffix in (("adaptive", "__alert"), ("static", "__static_alert")):
        flagged = daily[[k + suffix for k in dc["kpis"]]].any(axis=1)
        daily.loc[flagged].groupby("date").cell_id.nunique().reindex(sorted(daily.date.unique()), fill_value=0).to_csv(output / (method + "_flagged_cells_daily.csv"))
    summary = {"methods": metrics, "scenario_count": len(labels), "scenario_design": ec,
               "detector_config": dc, "execution_seconds": time.perf_counter() - started,
               "validation_alert_events": val_stats["alert_events_total"],
               "warning": "Synthetic events are controlled KPI perturbations, not verified real network failures. Precision/recall are event-level for this scenario design."}
    (output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Evaluation complete: {len(labels)} scenarios; results saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", default="data/processed/training/training.parquet")
    parser.add_argument("--validation", default="data/processed/final/validation.parquet")
    parser.add_argument("--test", default="data/processed/final/test.parquet")
    parser.add_argument("--detector-config", default="configs/detector.json")
    parser.add_argument("--evaluation-config", default="configs/evaluation.json")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        run(args.training, args.validation, args.test, args.detector_config,
            args.evaluation_config, args.output)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
