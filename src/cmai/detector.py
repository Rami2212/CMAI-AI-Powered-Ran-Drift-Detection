"""Fit and run the CMAI per-cell rolling Z-score detector."""
import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def read_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for field in ("window_hours", "persistence_hours", "min_history_hours"):
        if type(cfg.get(field)) is not int or cfg[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if cfg["min_history_hours"] > cfg["window_hours"]:
        raise ValueError("min_history_hours cannot exceed window_hours")
    if not isinstance(cfg.get("z_threshold"), (float, int)) or cfg["z_threshold"] <= 0:
        raise ValueError("z_threshold must be positive")
    if not cfg.get("kpis") or len(cfg["kpis"]) != len(set(cfg["kpis"])):
        raise ValueError("kpis must be a nonempty list of unique column names")
    return cfg


def fit(training, cfg):
    required = {"cell_id", "timestamp", "split", *cfg["kpis"]}
    missing = required - set(training.columns)
    if missing:
        raise ValueError(f"Training data is missing columns: {sorted(missing)}")
    if set(training["split"].dropna().unique()) != {"baseline"}:
        raise ValueError("Training input must contain baseline rows only")
    training = training.sort_values(["cell_id", "timestamp"])
    profiles, histories = {}, {}
    for cell, group in training.groupby("cell_id", sort=True):
        histories[cell] = {}
        for kpi in cfg["kpis"]:
            values = pd.to_numeric(group[kpi], errors="coerce").replace([np.inf, -np.inf], np.nan)
            observed = values.dropna()
            profiles[f"{cell}::{kpi}"] = {
                "n": int(observed.size),
                "mean": float(observed.mean()) if len(observed) else None,
                "std": float(observed.std(ddof=1)) if len(observed) > 1 else None,
            }
            # Preserve missing hours so the initial adaptive history is truly 168 hours.
            histories[cell][kpi] = [float(v) if pd.notna(v) else None for v in values.tail(cfg["window_hours"])]
    return {"format": "cmai-adaptive-zscore-v1", "config": cfg, "training_rows": len(training),
            "training_cells": int(training.cell_id.nunique()), "training_start_utc": training.timestamp.min().isoformat(),
            "training_end_utc": training.timestamp.max().isoformat(), "profiles": profiles,
            "initial_history": histories}


def detect_partition(frame, model, state, streaks, cfg):
    required = {"cell_id", "timestamp", "split", *cfg["kpis"]}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Input data is missing columns: {sorted(missing)}")
    frame = frame.sort_values(["cell_id", "timestamp"]).copy()
    if frame.duplicated(["cell_id", "timestamp"]).any():
        raise ValueError("Input has duplicate cell/timestamp rows")
    if set(frame["cell_id"].astype(str)) - set(model["initial_history"]):
        raise ValueError("Input contains cells that were not in training")
    alert_events = {k: 0 for k in cfg["kpis"]}
    candidates = {k: 0 for k in cfg["kpis"]}
    alerts = {k: 0 for k in cfg["kpis"]}
    observations = {k: 0 for k in cfg["kpis"]}
    for kpi in cfg["kpis"]:
        frame[kpi + "__zscore"] = np.nan
        frame[kpi + "__candidate"] = False
        frame[kpi + "__alert"] = False
    for cell, indexes in frame.groupby("cell_id", sort=False).groups.items():
        cell = str(cell)
        for idx in indexes:
            for kpi in cfg["kpis"]:
                value = frame.at[idx, kpi]
                key = (cell, kpi)
                history = state[cell][kpi]
                if pd.isna(value) or not np.isfinite(float(value)):
                    streaks[key] = 0
                    history.append(None)
                    continue
                observations[kpi] += 1
                past = np.asarray([x for x in history if x is not None and np.isfinite(x)], dtype=float)
                z = np.nan
                candidate = False
                if past.size >= cfg["min_history_hours"]:
                    mean = past.mean()
                    std = past.std(ddof=1) if past.size > 1 else 0.0
                    if std > 1e-12:
                        z = (float(value) - mean) / std
                        candidate = abs(z) >= cfg["z_threshold"]
                frame.at[idx, kpi + "__zscore"] = z
                frame.at[idx, kpi + "__candidate"] = candidate
                if candidate:
                    streaks[key] += 1
                    candidates[kpi] += 1
                    if streaks[key] == cfg["persistence_hours"]:
                        alert_events[kpi] += 1
                    if streaks[key] >= cfg["persistence_hours"]:
                        frame.at[idx, kpi + "__alert"] = True
                        alerts[kpi] += 1
                    # Candidate points never enter the adaptive reference history.
                    history.append(None)
                else:
                    streaks[key] = 0
                    history.append(float(value))
    stats = {"rows": len(frame), "observations_by_kpi": observations,
             "candidate_points_by_kpi": candidates, "alert_points_by_kpi": alerts,
             "alert_events_by_kpi": alert_events,
             "alert_events_total": sum(alert_events.values()),
             "alert_points_total": sum(alerts.values()),
             "window_hours": cfg["window_hours"], "z_threshold": cfg["z_threshold"],
             "persistence_hours": cfg["persistence_hours"]}
    return frame, stats


def run(training_path, validation_path, test_path, output_path, config_path):
    output = Path(output_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; select a new run directory")
    cfg = read_config(config_path)
    training = pd.read_parquet(training_path)
    validation = pd.read_parquet(validation_path)
    test = pd.read_parquet(test_path)
    if set(validation["split"].unique()) != {"validation"} or set(test["split"].unique()) != {"test"}:
        raise ValueError("Validation/test files have unexpected split labels")
    model = fit(training, cfg)
    state = {cell: {kpi: deque(values, maxlen=cfg["window_hours"])
                    for kpi, values in per_kpi.items()}
             for cell, per_kpi in model["initial_history"].items()}
    streaks = {(cell, kpi): 0 for cell in state for kpi in cfg["kpis"]}
    validation_alerts, val_stats = detect_partition(validation, model, state, streaks, cfg)
    # Carry only the causal validation state into the held-out test period.
    test_alerts, test_stats = detect_partition(test, model, state, streaks, cfg)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    validation_alerts.to_parquet(output / "validation_alerts.parquet", index=False)
    test_alerts.to_parquet(output / "test_alerts.parquet", index=False)
    summary = {"method": "per-cell, per-KPI adaptive rolling Z-score",
               "training_rows": len(training), "validation": val_stats, "test": test_stats,
               "interpretation": "Alert counts are detector outputs, not false-positive/recall metrics; no verified drift labels are included."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Trained baseline profiles for {model['training_cells']} cells; "
          f"validation alerts={val_stats['alert_events_total']}, test alerts={test_stats['alert_events_total']}; "
          f"saved to {output}")


def train_only(training_path, output_path, config_path):
    output = Path(output_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Training output directory must be empty; select a new run directory")
    cfg = read_config(config_path)
    training = pd.read_parquet(training_path)
    model = fit(training, cfg)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    kpis = {}
    for kpi in cfg["kpis"]:
        profiles = [v for key, v in model["profiles"].items() if key.endswith("::" + kpi)]
        kpis[kpi] = {"cells_fitted": len(profiles), "cells_with_values": sum(p["n"] > 0 for p in profiles),
                     "observations": sum(p["n"] for p in profiles)}
    summary = {"training_rows": model["training_rows"], "training_cells": model["training_cells"],
               "training_start_utc": model["training_start_utc"], "training_end_utc": model["training_end_utc"],
               "method": "unsupervised per-cell and per-KPI adaptive rolling Z-score",
               "parameters": cfg, "kpis": kpis,
               "labels": "No supervised anomaly labels; baseline measurements fit normal reference profiles."}
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete: {model['training_rows']:,} rows, {model['training_cells']} cells; saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", default="data/processed/training/training.parquet")
    parser.add_argument("--validation", default="data/processed/final/validation.parquet")
    parser.add_argument("--test", default="data/processed/final/test.parquet")
    parser.add_argument("--config", default="configs/detector.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-only", action="store_true",
                        help="Fit baseline profiles only; skip validation and test processing")
    args = parser.parse_args()
    try:
        if args.train_only:
            train_only(args.training, args.output, args.config)
        else:
            run(args.training, args.validation, args.test, args.output, args.config)
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(1, f"Pipeline failed: {exc}\n")


if __name__ == "__main__":
    main()
