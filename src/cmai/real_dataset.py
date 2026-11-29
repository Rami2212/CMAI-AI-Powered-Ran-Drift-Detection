"""Prepare verified Dataset_03 LTE observations, never synthetic measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from cmai.prepare import digest, prepare

ARCHIVE_MD5 = "f9e3517853f6a21f3b49ad089f1b8da0"
SOURCE = "https://doi.org/10.5281/zenodo.17815388"
MAPPING = {
    "rb_utilization": "4G RB utilization",
    "cqi_rank1": "4G CQI rank 1",
    "dl_data_volume": "4G data volume DL",
    "active_users_dl": "4G active users DL",
    "rrc_users": "4G RRC users",
}


def verify_archive(path):
    checksum = hashlib.md5()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != ARCHIVE_MD5:
        raise ValueError("Dataset_03 checksum differs from the published Zenodo MD5")


def aggregate_member(archive, member, destination):
    """Aggregate unordered source rows with per-KPI counts, preserving gaps."""
    band = Path(member).stem.removeprefix("Dataset_03_")
    baseband = Path(member).parent.name
    parts = []
    report = {"member": member, "raw_rows": 0, "invalid_keys": 0,
              "invalid_kpi_values": {k: 0 for k in MAPPING}}
    with archive.open(member) as stream:
        for frame in pd.read_csv(stream, usecols=["Base station", "Sector", "Timestamp", *MAPPING.values()],
                                 dtype={"Base station": "string", "Sector": "string"}, chunksize=150_000):
            report["raw_rows"] += len(frame)
            timestamp = pd.to_datetime(frame["Timestamp"], format="%Y-%m-%d %H:%M:%S", errors="coerce", utc=True)
            valid = timestamp.notna() & frame["Base station"].notna() & frame["Sector"].notna()
            report["invalid_keys"] += int((~valid).sum())
            frame = frame.loc[valid].copy()
            timestamp = timestamp.loc[valid]
            # Do not collapse bands, basebands or sectors into the same cell.
            frame["cell_id"] = baseband + "|" + band + "|" + frame["Base station"] + "|sector=" + frame["Sector"]
            frame["timestamp"] = timestamp.dt.floor("h")
            frame["slot"] = timestamp.dt.minute // 15
            if ((timestamp.dt.minute % 15 != 0) | timestamp.dt.second.ne(0)).any():
                raise ValueError(f"Unexpected sampling cadence in {member}")
            for name, source in MAPPING.items():
                values = pd.to_numeric(frame[source], errors="coerce")
                keep = np.isfinite(values) & values.ge(0)
                if name == "cqi_rank1":
                    keep &= values.le(15)
                report["invalid_kpi_values"][name] += int((~keep).sum())
                frame[name] = values.where(keep)
            group = frame.groupby(["cell_id", "timestamp"], sort=False)
            sums = group[list(MAPPING)].sum().add_suffix("__sum")
            counts = group[list(MAPPING)].count().add_suffix("__count")
            # Bit mask detects duplicate time slots even across CSV chunks.
            frame["slot_bit"] = 2 ** frame["slot"]
            slots = frame.groupby(["cell_id", "timestamp", "slot"], sort=False).size()
            if slots.gt(1).any():
                raise ValueError(f"Duplicate cell/time observations in {member}")
            part = sums.join(counts)
            part["slot_mask"] = group.slot_bit.sum()
            part["source_samples"] = group.size()
            parts.append(part)
            if len(parts) % 10 == 0:
                print(f"  {band}: {report['raw_rows']:,} source rows read", flush=True)
    combined = pd.concat(parts)
    grouped = combined.groupby(level=["cell_id", "timestamp"], sort=True)
    # Slot masks need bitwise OR as well as sum to detect repeated slots.
    masks = grouped.slot_mask.agg(lambda values: np.bitwise_or.reduce(values.to_numpy(dtype=np.int64)))
    totals = grouped.sum()
    if totals.slot_mask.ne(masks).any() or totals.source_samples.gt(4).any():
        raise ValueError(f"Duplicate source slots across chunks in {member}")
    hourly = pd.DataFrame(index=totals.index)
    for name in MAPPING:
        values = totals[name + "__sum"]
        if name != "dl_data_volume":
            values = values / totals[name + "__count"].replace(0, np.nan)
        hourly[name] = values.where(totals[name + "__count"].eq(4))
    hourly.reset_index().to_csv(destination, index=False)
    report.update({"hourly_rows": len(hourly), "cells": hourly.index.get_level_values("cell_id").nunique(),
                   "first_hour": hourly.index.get_level_values("timestamp").min().isoformat(),
                   "last_hour": hourly.index.get_level_values("timestamp").max().isoformat()})
    return report


def run(archive_path, staging, output, start=None):
    staging, output = Path(staging), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Final output directory must be empty")
    staging.mkdir(parents=True, exist_ok=True)
    print("Verifying archive checksum...", flush=True)
    verify_archive(archive_path)
    reports, files = [], []
    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(n for n in archive.namelist() if "_LTE_" in n and n.endswith(".csv"))
        if len(members) != 3:
            raise ValueError("Expected the three Dataset_03 LTE band files")
        for member in members:
            destination = staging / (Path(member).stem + "_hourly.csv")
            cache = destination.with_suffix(".json")
            if destination.exists() and cache.exists():
                report = json.loads(cache.read_text(encoding="utf-8"))
                if report.get("hourly_sha256") != digest(destination):
                    raise ValueError(f"Staged CSV changed: {destination}; use a fresh staging directory")
                print(f"Reusing {destination}", flush=True)
            else:
                print(f"Aggregating {member}...", flush=True)
                report = aggregate_member(archive, member, destination)
                report["hourly_sha256"] = digest(destination)
                cache.write_text(json.dumps(report, indent=2), encoding="utf-8")
            reports.append(report)
            files.append(destination)
    # Source header exposes one RB counter, not separate UL and DL PRB counters.
    cfg = {"timestamp_column": "timestamp", "cell_column": "cell_id", "technology_column": None,
           "delimiter": ",", "timestamp_format": "ISO8601", "timezone": "UTC", "start": start,
           "max_cells": 100, "days": {"baseline": 49, "validation": 14, "test": 21},
           "min_baseline_coverage": 0.9, "min_samples_per_hour": 1, "forward_fill_hours": 0,
           "kpis": {name: {"column": name, "aggregation": "sum" if name == "dl_data_volume" else "mean", "min": 0}
                    for name in MAPPING}}
    cfg["kpis"]["cqi_rank1"]["max"] = 15
    report = prepare(files, cfg, output)
    all_frames = [pd.read_parquet(output / f"{split}.parquet") for split in ("baseline", "validation", "test")]
    full = pd.concat(all_frames).sort_values(["cell_id", "timestamp"])
    full.to_parquet(output / "dataset.parquet", index=False)
    full.to_csv(output / "dataset.csv", index=False)
    for split, frame in zip(("baseline", "validation", "test"), all_frames):
        frame.to_csv(output / f"{split}.csv", index=False)
    metadata = {"source_doi": SOURCE, "archive_md5": ARCHIVE_MD5, "synthetic": False,
                "license": "CC BY 4.0", "source_reports": reports, "counter_mapping": MAPPING,
                "cell_identity": "baseband|LTE_band|base_station|sector",
                "aggregation": "Four valid 15-minute observations required per KPI/hour; volume sum, others arithmetic mean",
                "imputation": "None; missing measurements remain missing with explicit flags",
                "units": "Source numeric units retained without rescaling; consult the source data descriptor",
                "proposal_deviation": "Separate UL/DL PRB counters unavailable. Use source RB utilization and RRC users; CQI is specifically rank 1.",
                "selection": "Baseline-only coverage ranking, no validation/test-based selection",
                "source_citation": "Lehoczky et al. Performance Management Counters from Live 5G, 4G and 2G Radio Access Network (2026). DOI:10.5281/zenodo.17815388; DOI:10.1038/s41597-026-07723-0"}
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame({"cell_id": report["selected_cells"]}).to_csv(output / "selected_cells.csv", index=False)
    print(f"REAL DATASET: {len(full):,} rows, {len(report['selected_cells'])} cells at {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="data/raw/Dataset_03.verified.zip")
    parser.add_argument("--staging", default="data/interim/dataset03")
    parser.add_argument("--output", default="data/processed/final")
    parser.add_argument("--start", help="Explicit UTC window start; defaults to earliest source day")
    args = parser.parse_args()
    run(args.archive, args.staging, args.output, args.start)


if __name__ == "__main__":
    main()
