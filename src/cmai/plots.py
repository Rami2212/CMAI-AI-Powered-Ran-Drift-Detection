"""Create exportable figures from saved research results."""
import argparse
import json
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run(root):
    root = Path(root)
    results = json.loads((root / "evaluation/evaluation_summary.json").read_text())["methods"]
    output = root / "figures"
    output.mkdir(exist_ok=True)
    labels = ["Precision", "Recall", "F1"]
    fields = ["event_precision_in_injected_cases", "event_recall", "event_f1"]
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    x = np.arange(3)
    for n, method in enumerate(("adaptive", "static")):
        bars = ax.bar(x + (n-.5)*.35, [results[method][f] for f in fields], width=.35, label=method.capitalize())
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
    ax.set(xticks=x, xticklabels=labels, ylim=(0,1), ylabel="Event-level score",
           title="Retrospective synthetic KPI perturbation evaluation")
    ax.legend()
    for extension in ("png", "svg"):
        fig.savefig(output / ("detector_comparison." + extension), dpi=180)
    plt.close(fig)
    strata = pd.read_csv(root / "evaluation/stratified_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
    for ax, field, title in zip(axes, ("magnitude_percent_of_baseline_mean", "ramp_duration_hours"),
                                ("Magnitude (% of training mean)", "Ramp duration (hours)")):
        sub = strata.loc[strata.dimension.eq(field)].copy()
        sub["number"] = sub.value.str.extract(r"(\d+)").astype(float)
        for method in ("adaptive", "static"):
            group = sub.loc[sub.method.eq(method)].sort_values("number")
            ax.plot(group.number, group.recall, marker="o", label=method.capitalize())
        ax.set(xlabel=title, ylabel="Event recall", ylim=(0,1))
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle("Synthetic drift sensitivity (dependent scenario samples)")
    for extension in ("png", "svg"):
        fig.savefig(output / ("scenario_sensitivity." + extension), dpi=180)
    plt.close(fig)
    print(f"Figures saved to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/results/research_v2")
    run(parser.parse_args().root)
