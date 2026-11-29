"""Reproducible validation selection followed by a frozen retrospective test run."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import time

import pandas as pd

from cmai.detector import fit, detect_partition, read_config, run as detect_run
from cmai.evaluation import make_scenarios, summarize, static_detect, run as evaluate_run


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected_path = output / "selected_detector.json"
    train = pd.read_parquet("data/processed/final/baseline.parquet")
    validation = pd.read_parquet("data/processed/final/validation.parquet")
    cfg = read_config("configs/detector.json")
    ec = json.loads(Path("configs/evaluation.json").read_text())
    if not selected_path.exists():
        started = time.perf_counter()
        records = []
        # Smaller, predeclared development suite; final suite uses all five seeds.
        dev = {**ec, "seeds": [101], "warmup_hours": 48}
        for threshold in (2.0, 3.0, 4.0):
            for persistence in (3, 6):
                current = {**cfg, "z_threshold": threshold, "persistence_hours": persistence}
                model = fit(train, current)
                # Validation is the scenario target; no test data is read here.
                _, labels, _ = make_scenarios(train, validation.iloc[:0], validation, model, current, dev)
                state = {c: {k: deque(v, maxlen=current["window_hours"]) for k, v in ks.items()}
                         for c, ks in model["initial_history"].items()}
                streaks = {(c, k): 0 for c in state for k in current["kpis"]}
                control, _ = detect_partition(validation, model, state, streaks, current)
                static, _ = static_detect(validation, model, current)
                for k in current["kpis"]:
                    control[k + "__static_alert"] = static[k + "__static_alert"]
                metrics = summarize(labels, control, current)["adaptive"]
                records.append({"z_threshold": threshold, "persistence_hours": persistence, **metrics})
                print(f"Validation threshold={threshold}, persistence={persistence}: F1={metrics['event_f1']:.4f}", flush=True)
        # F1 first, then lower normal alert burden; no test-based selection.
        chosen = max(records, key=lambda r: (r["event_f1"], -r["normal_control_alert_events_per_cell_kpi_day"]))
        selected = {**cfg, **{k: chosen[k] for k in ("z_threshold", "persistence_hours")}}
        pd.DataFrame(records).to_csv(output / "validation_search.csv", index=False)
        (output / "selection_protocol.json").write_text(json.dumps({
            "criterion": "maximum validation synthetic event F1; tie-break lower untouched validation alert burden",
            "development_scenarios": dev, "selection_seconds": time.perf_counter() - started,
            "test_previously_inspected": True,
            "warning": "Retrospective study. Prior test inspection prevents a pristine unseen-test claim. Historical control is unlabeled; alert burden is not a verified false-positive rate."
        }, indent=2))
        selected_path.write_text(json.dumps(selected, indent=2))
    if not (output / "detection/summary.json").exists():
        detect_run("data/processed/final/baseline.parquet", "data/processed/final/validation.parquet",
                   "data/processed/final/test.parquet", output / "detection", selected_path)
    if not (output / "evaluation/evaluation_summary.json").exists():
        evaluate_run("data/processed/final/baseline.parquet", "data/processed/final/validation.parquet",
                     "data/processed/final/test.parquet", selected_path, "configs/evaluation.json", output / "evaluation")
    hashes = {}
    for path in (selected_path, Path("configs/evaluation.json"), *Path("src/cmai").glob("*.py")):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "experiment_hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/results/research_v2")
    run(parser.parse_args().output)
