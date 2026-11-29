"""Render paper figures directly from archived metric tables."""

import csv
from itertools import groupby
import json
from pathlib import Path


def render(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    caption = f"{meta['dataset_version']} · {meta['evaluation_protocol']} · {meta['run_id']}"
    output = directory / "figures"
    written = []

    def save(fig, name):
        output.mkdir(exist_ok=True)
        fig.suptitle(caption, fontsize=8)
        fig.tight_layout()
        try:
            for extension in ("png", "svg"):
                path = output / f"{name}.{extension}"
                fig.savefig(path, dpi=300)
                written.append(path)
        finally:
            plt.close(fig)

    def table(name):
        path = directory / name
        if not path.exists():
            return []
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def plot(rows, x, metric, label):
        points = [row for row in rows if row.get(x) and row.get(metric)]
        if not points:
            return
        fig, ax = plt.subplots()
        for algorithm, group in groupby(sorted(points, key=lambda row: row.get(label, "")),
                                        key=lambda row: row.get(label, "")):
            series = list(group)
            try:
                values = sorted((float(row[x]), float(row[metric])) for row in series)
            except ValueError:
                values = [(row[x], float(row[metric])) for row in series]
            ax.plot(*zip(*values), marker="o", label=algorithm or metric)
        ax.set(xlabel=x, ylabel=metric)
        ax.legend()
        save(fig, f"{metric}_by_{x}")

    summary = table("summary.csv")
    for x in ("mic_count", "snr_db", "condition"):
        for metric in ("si_sdr_db", "si_sdri_db", "rtf", "parameters", "macs"):
            plot(summary, x, metric, "algorithm")
    zones = table("per_zone_metrics.csv")
    for metric in ("si_sdr_db", "si_sdri_db"):
        for mic, group in groupby(sorted(zones, key=lambda row: row.get("mic_count", "")),
                                  key=lambda row: row.get("mic_count", "")):
            plot([dict(row, zone=f"{row['zone']}-{mic}MIC") for row in group if row.get("zone")],
                 "zone", metric, "algorithm")
            if written and written[-1].stem == f"{metric}_by_zone":
                for index in (-2, -1):
                    path = written[index]
                    written[index] = path.rename(path.with_stem(f"{path.stem}_{mic}MIC"))
    history = table("training_history.csv")
    for metric in ("loss", "si_sdr_db", "si_sdri_db", "train_loss", "val_loss"):
        plot(history, "step", metric, "split")
    matrix = directory / "crosstalk_matrix.json"
    if matrix.exists():
        spec = json.loads(matrix.read_text(encoding="utf-8"))
        for name, entry in spec.items():
            if not isinstance(entry, dict) or "values" not in entry:
                continue
            fig, ax = plt.subplots()
            image = ax.imshow(entry["values"])
            ax.set(xticks=range(4), yticks=range(4), xticklabels=("FL", "FR", "RL", "RR"),
                   yticklabels=("FL", "FR", "RL", "RR"), xlabel="Reference zone", ylabel="Output zone")
            fig.colorbar(image, label=entry.get("metric", "Crosstalk"))
            save(fig, f"crosstalk_{name}")
    return written
