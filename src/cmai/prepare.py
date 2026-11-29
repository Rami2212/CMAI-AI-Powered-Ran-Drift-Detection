"""Reproducible CSV-to-hourly RAN preparation. Run with python -m cmai.prepare."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(cfg["days"]) != {"baseline", "validation", "test"}:
        raise ValueError("days must define baseline, validation and test")
    if any(type(v) is not int or v <= 0 for v in cfg["days"].values()):
        raise ValueError("Split days must be positive integers")
    for key in ("max_cells", "min_samples_per_hour"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["forward_fill_hours"]) is not int or cfg["forward_fill_hours"] < 0:
        raise ValueError("forward_fill_hours must be a nonnegative integer")
    if not 0 <= cfg["min_baseline_coverage"] <= 1:
        raise ValueError("min_baseline_coverage must be between 0 and 1")
    names = [cfg["timestamp_column"], cfg["cell_column"]]
    names += [v["column"] for v in cfg["kpis"].values()]
    if not cfg["kpis"] or len(names) != len(set(names)):
        raise ValueError("Specify nonempty KPIs and unique source columns")
    for name, rule in cfg["kpis"].items():
        if rule["aggregation"] not in {"mean", "sum", "max", "min"}:
            raise ValueError(f"Unsupported aggregation for {name}")
        if rule.get("min", -np.inf) > rule.get("max", np.inf):
            raise ValueError(f"Invalid bounds for {name}")
    return cfg


def load_raw(files, cfg):
    parts = []
    report = {"input_rows": 0, "technology_excluded": 0, "invalid_keys": 0}
    tc, cc = cfg["timestamp_column"], cfg["cell_column"]
    columns = [tc, cc] + [r["column"] for r in cfg["kpis"].values()]
    tech = cfg.get("technology_column")
    if tech:
        columns.append(tech)
    for path in files:
        for frame in pd.read_csv(path, sep=cfg.get("delimiter", ","),
                                 usecols=columns, dtype={cc: "string"}, chunksize=200_000):
            report["input_rows"] += len(frame)
            if tech:
                keep = frame[tech].astype(str).str.strip().eq(str(cfg["technology_value"]))
                report["technology_excluded"] += int((~keep).sum())
                frame = frame.loc[keep].copy()
            timestamps = pd.to_datetime(frame[tc], format=cfg.get("timestamp_format"), errors="coerce")
            if timestamps.dt.tz is None:
                timestamps = timestamps.dt.tz_localize(cfg["timezone"], ambiguous="NaT", nonexistent="NaT")
            frame[tc] = timestamps.dt.tz_convert("UTC")
            frame[cc] = frame[cc].str.strip().replace("", pd.NA)
            valid = frame[tc].notna() & frame[cc].notna()
            report["invalid_keys"] += int((~valid).sum())
            parts.append(frame.loc[valid, [tc, cc] + [r["column"] for r in cfg["kpis"].values()]])
    raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if raw.empty:
        raise ValueError("No valid rows for the configured technology")
    raw = raw.rename(columns={tc: "timestamp", cc: "cell_id", **{v["column"]: k for k, v in cfg["kpis"].items()}})
    report["exact_duplicates"] = int(raw.duplicated().sum())
    raw = raw.drop_duplicates()
    if raw.duplicated(["timestamp", "cell_id"]).any():
        raise ValueError("Conflicting rows for the same cell and timestamp; resolve source duplicates first")
    report["invalid_kpi_values"] = {}
    for name, rule in cfg["kpis"].items():
        values = pd.to_numeric(raw[name], errors="coerce")
        valid = np.isfinite(values) & values.ge(rule.get("min", -np.inf)) & values.le(rule.get("max", np.inf))
        report["invalid_kpi_values"][name] = int((~valid).sum())
        raw[name] = values.where(valid)
    return raw.sort_values(["cell_id", "timestamp"]), report


def prepare(files, cfg, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be empty; choose a new run directory")
    raw, report = load_raw(files, cfg)
    start = pd.Timestamp(cfg["start"]) if cfg.get("start") else raw.timestamp.min().floor("D")
    start = start.tz_localize(cfg["timezone"]) if start.tzinfo is None else start
    start = start.tz_convert("UTC")
    if start != start.floor("h"):
        raise ValueError("start must align to an hour")
    baseline_end = start + pd.Timedelta(cfg["days"]["baseline"], unit="D")
    validation_end = baseline_end + pd.Timedelta(cfg["days"]["validation"], unit="D")
    end = validation_end + pd.Timedelta(cfg["days"]["test"], unit="D")
    raw = raw.loc[raw.timestamp.ge(start) & raw.timestamp.lt(end)].copy()
    if raw.empty:
        raise ValueError("No observations in the configured window")
    raw["timestamp"] = raw.timestamp.dt.floor("h")
    keys = ["cell_id", "timestamp"]
    grouped = raw.groupby(keys, sort=True)
    hourly = pd.DataFrame(index=grouped.size().index)
    for name, rule in cfg["kpis"].items():
        series = grouped[name]
        values = series.sum(min_count=1) if rule["aggregation"] == "sum" else series.agg(rule["aggregation"])
        hourly[name] = values.where(series.count().ge(cfg["min_samples_per_hour"]))
    baseline = hourly.loc[hourly.index.get_level_values("timestamp") < baseline_end]
    expected = cfg["days"]["baseline"] * 24
    coverage = baseline.notna().groupby(level="cell_id").sum().div(expected).min(axis=1)
    eligible = coverage[coverage.ge(cfg["min_baseline_coverage"])]
    # Coverage ranking uses baseline only; ties are deterministic by cell ID.
    selected = eligible.sort_index().sort_values(ascending=False, kind="stable").head(cfg["max_cells"]).index.tolist()
    if not selected:
        raise ValueError("No cells meet baseline coverage; inspect data, mappings, window and sampling interval")
    index = pd.MultiIndex.from_product([selected, pd.date_range(start, end, freq="h", inclusive="left")], names=keys)
    hourly = hourly.reindex(index).reset_index()
    hourly["split"] = np.select([hourly.timestamp.lt(baseline_end), hourly.timestamp.lt(validation_end)], ["baseline", "validation"], default="test")
    for name in cfg["kpis"]:
        hourly[name + "__missing"] = hourly[name].isna()
        if cfg["forward_fill_hours"]:
            # Causal only, and deliberately reset at partition boundaries.
            hourly[name] = hourly.groupby(["cell_id", "split"], sort=False)[name].ffill(limit=cfg["forward_fill_hours"])
        hourly[name + "__imputed"] = hourly[name + "__missing"] & hourly[name].notna()
    report.update({"selected_cells": selected, "baseline_coverage": {k: float(coverage[k]) for k in selected},
                   "start_utc": start.isoformat(), "end_exclusive_utc": end.isoformat(),
                   "eligible_cells": len(eligible), "rows": len(hourly), "splits": {},
                   "missing_after_fill": {k: int(hourly[k].isna().sum()) for k in cfg["kpis"]}})
    output.mkdir(parents=True, exist_ok=True)
    for split, frame in hourly.groupby("split", sort=False):
        frame.to_parquet(output / f"{split}.parquet", index=False)
        report["splits"][split] = len(frame)
    (output / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    report["inputs"] = [{"path": str(p.resolve()), "sha256": digest(p)} for p in files]
    (output / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def demo(output):
    path = Path(output)
    if path.exists():
        raise ValueError("Demo destination already exists")
    rng = np.random.default_rng(42)
    times = pd.date_range("2026-01-01", periods=84 * 96, freq="15min", tz="UTC")
    frames = []
    for cell in range(3):
        size = len(times)
        frames.append(pd.DataFrame({"timestamp": times, "cell_id": f"cell_{cell:03}", "technology": "4G",
            "dl_prb_utilization": rng.uniform(10, 80, size), "ul_prb_utilization": rng.uniform(5, 60, size),
            "cqi": rng.uniform(5, 15, size), "dl_data_volume": rng.uniform(100, 1000, size),
            "active_users": rng.integers(1, 100, size)}))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("demo", help="Generate synthetic example data, not research observations")
    gen.add_argument("--output", required=True)
    inspect = commands.add_parser("inspect", help="Print CSV column names and a small sample")
    inspect.add_argument("--input", required=True)
    inspect.add_argument("--delimiter", default=",")
    run = commands.add_parser("run")
    run.add_argument("--input", nargs="+", required=True, help="CSV files or directories recursively containing CSV files")
    run.add_argument("--config", default="configs/preparation.json")
    run.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            demo(args.output)
            print(f"Synthetic CSV written to {args.output}")
        elif args.command == "inspect":
            print(pd.read_csv(args.input, sep=args.delimiter, nrows=5).to_string(index=False))
        else:
            files = sorted({p for item in args.input for p in (Path(item).rglob("*.csv") if Path(item).is_dir() else [Path(item)])})
            if not files:
                raise ValueError("No CSV files found")
            report = prepare(files, read_config(args.config), args.output)
            print(f"Prepared {report['rows']} rows across {len(report['selected_cells'])} cells in {args.output}")
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
