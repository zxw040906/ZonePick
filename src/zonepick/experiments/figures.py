"""根据归档指标表生成论文图表。"""

import csv
from itertools import groupby
from statistics import mean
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
                if extension == "svg":
                    svg = path.read_text(encoding="utf-8")
                    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                                    encoding="utf-8")
                written.append(path)
        finally:
            plt.close(fig)

    def table(name):
        path = directory / name
        if not path.exists():
            return []
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def plot(rows, x, metric, label, suffix=""):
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
            series_label = "Training window mean" if label == "split" and algorithm == "train_mean" else algorithm
            if label == "split" and algorithm == "train" and series[0].get("record_kind"):
                series_label = "Observed training"
            if label == "split" and algorithm == "val" and series[0].get("record_kind"):
                series_label = "Observed validation"
            ax.plot(*zip(*values), marker="o", label=series_label or metric)
        ax.set(xlabel=x, ylabel=metric)
        ax.legend()
        save(fig, f"{metric}_by_{x}{suffix}")

    summary = table("summary.csv")
    for x in ("mic_count", "snr_db", "condition"):
        for metric in ("si_sdr_db", "si_sdri_db", "rtf", "parameters", "macs"):
            plot(summary, x, metric, "algorithm")
    zones = table("per_zone_metrics.csv")
    for metric in ("si_sdr_db", "si_sdri_db"):
        for mic, group in groupby(sorted(zones, key=lambda row: row.get("mic_count", "")),
                                  key=lambda row: row.get("mic_count", "")):
            plot(list(group), "zone", metric, "algorithm", f"_{mic}MIC" if mic else "")
    scenes = table("per_scene_metrics.csv")
    statfile = directory / "statistics.json"
    stats = json.loads(statfile.read_text(encoding="utf-8")) if statfile.exists() else {}
    if "speakers_per_scene" in stats:
        fig, axes = plt.subplots(2, 4, figsize=(13, 5))
        for ax, (key, label) in zip(axes.ravel(), (
            ("speakers_per_scene", "Speakers"), ("occupancy", "Zone occupancy"),
            ("snr", "SNR (dB)"), ("overlap_bins", "Overlap deciles"),
            ("languages", "Language"), ("absorption", "Absorption"),
            ("noise_types", "Noise material"), ("schedules", "Schedule")
        )):
            values = stats[key]
            labels = sorted(values)
            if key == "snr":
                labels = [label for label in ("minus5", "0", "5", "10", "15", "20", "None") if label in values]
            ticks = [label.replace("minus", "-").replace("None", "clean") for label in labels]
            ax.bar(ticks, [values[label] for label in labels], color="#4b78d7")
            ax.set_title(label)
            if any(len(label)>7 for label in ticks):
                ax.tick_params(axis="x", labelrotation=24)
        fig.text(.5,.01, f"{stats['scenes']} scenes · {stats['new_scenes_per_second']:.2f} scenes/s · {stats['bytes']/1e9:.2f} GB", ha="center")
        fig.subplots_adjust(bottom=.15)
        save(fig, "dataset_quality")
    if scenes and "x_m" in scenes[0]:
        fig, ax = plt.subplots()
        for zone in ("FL", "FR", "RL", "RR"):
            selected = [r for r in scenes if r["zone"] == zone]
            ax.scatter([float(r["x_m"]) for r in selected], [float(r["y_m"]) for r in selected], s=10, label=zone)
        ax.invert_yaxis()
        ax.set(xlabel="Cabin x (m)", ylabel="Cabin y (m)")
        ax.legend()
        save(fig, "sampled_mouth_positions")
    if scenes:
        for metric in ("si_sdr_db", "si_sdri_db"):
            averages = {}
            for row in scenes:
                if row.get("snr_db") and row.get(metric):
                    key = (row["mic_count"], row["algorithm"], round(float(row["snr_db"]), 3))
                    averages.setdefault(key, []).append(float(row[metric]))
            for mic in meta["mic_counts"]:
                records = [dict(algorithm=algorithm, snr_db=snr, **{metric: mean(values)})
                           for (count, algorithm, snr), values in averages.items() if str(mic) == count]
                plot(records, "snr_db", metric, "algorithm", f"_{mic}MIC")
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
