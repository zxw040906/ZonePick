"""CPU amplitude/polarity analysis for the existing EXP-0010 archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch

from zonepick.datasets.generate import digest as object_digest
from zonepick.evaluation.incremental import condition, file_sha, prediction_keys
from zonepick.evaluation.metrics import AMPLITUDE_FIELDS, amplitude_scores, si_sdr
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.car_geometry import geometry_for_scene
from zonepick.training.train import load_model, read_checkpoint

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments/neural/R-a93ac905fe9041d5829cfe8ab60feb43_research"
PUBLIC = next((ROOT / "experiments/neural/spatialnet").glob("EXP-0017_*"))
DATA = ROOT / "data/scenes/small_v2"
CONFIG = json.loads((DATA / "dataset_info.json").read_text())["config"]
CACHE = ROOT / "runs/web-v2-preview"
MODEL = "spatialnet_small"
STAGES = {
    "Public": ("e74257e8", 116000), "A1000": ("309ea031", 1000),
    "B1000": ("a0ea802d", 1000), "C1000": ("37c56183", 1000),
    "D1000": ("836de744", 1000), "A4000": ("80941f28", 4000),
    "D4000": ("e63a6195", 4000), "A12000": ("a1a54104", 12000),
    "D12000": ("739417af", 12000),
}
CAL_MODELS = ("Public", "D12000")
CAL_INDICES = range(16)


def json_read(path):
    return json.loads(path.read_text())


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint(checkpoint_id):
    directory, filename = checkpoint_id.rsplit(".", 2)[:2]
    return ROOT / "checkpoints" / directory / (filename + ".pt")


def scene_data(split, index, *, reference=True):
    size = CONFIG["shard_size"]
    path = DATA / split / f"{index // size * size:06d}.h5"
    with h5py.File(path, "r") as store:
        item = index % size
        metadata = json.loads(store["metadata"][item])
        mixture = geometry_for_scene(metadata).layout(8).select(store["mixture"][item])
        target = store["reference"][item] if reference else None
        return mixture, target, metadata


@lru_cache(maxsize=2)
def cpu_model(path, digest):
    return load_model(path, expected_sha256=digest)[0]


def predict(task):
    label, path, digest, split, index, out = task
    torch.set_num_threads(1)
    mixture, _, metadata = scene_data(split, index, reference=False)
    model = cpu_model(path, digest)
    start = perf_counter()
    with torch.inference_mode():
        predicted = model(torch.from_numpy(mixture[None]))[0].numpy()
    elapsed = perf_counter() - start
    if predicted.shape != (4, mixture.shape[-1]) or not np.isfinite(predicted).all():
        raise ValueError(f"Invalid estimate for {label}: {metadata['scene_id']}")
    np.save(out / f"{label}-{metadata['scene_id']}.npy", predicted, allow_pickle=False)
    return dict(model=label, scene=metadata["scene_id"], seconds=elapsed)


def checkpoint_identity(path):
    state = read_checkpoint(path)
    model = state["model"]
    fingerprints = {
        key: [str(tensor.dtype), list(tensor.shape),
              sha256(tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()]
        for key, tensor in model.items()
    }
    return dict(file=path.name, step=state["step"], sha256=file_sha(path),
                model_config=state["model_config"], compatibility=state["compatibility"],
                tensor_sha256=sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest())


def collect():
    common, _, version = condition(ROOT, DATA, CONFIG, "val", 0, 32, 8)
    evidence, selected, rows, scopes = {}, {}, [], []
    for label, (suffix, step) in STAGES.items():
        archive = PUBLIC if label == "Public" else ARCHIVE
        candidates = []
        for record in sorted((archive / "evaluations").glob("EVAL*/*.json")):
            revision = json_read(record)
            identity = revision["identity"]
            part = revision["parts"].get(MODEL)
            if not part or not identity["stage"].endswith(suffix):
                continue
            scopes.append(dict(model=label, scenes=len(identity["scene_ids"]),
                               first=identity["scene_ids"][0], last=identity["scene_ids"][-1],
                               checkpoint=revision["checkpoint_id"], revision=revision["revision"],
                               run=revision["run_id"], metrics=" ".join(part["metrics"]),
                               evaluation=revision["evaluation_id"]))
            if len(identity["scene_ids"]) == 32 and set(AMPLITUDE_FIELDS) <= set(part["metrics"]):
                candidates.append((revision["revision"], record, revision, part))
        _, record, revision, part = max(candidates)
        identity = revision["identity"]
        if any(identity[key] != value for key, value in common.items()) or identity["neural_version"] != version:
            raise ValueError(f"Incompatible evaluation condition: {label}")
        path = checkpoint(revision["checkpoint_id"])
        snapshots = {p.name: checkpoint_identity(p) for p in sorted(path.parent.glob("*.pt"))
                     if p.name in {"best.pt", "latest.pt", "keep-8000.pt", "keep-12000.pt"}}
        evaluated = snapshots[path.name]
        assert evaluated["step"] == step and evaluated["sha256"] == identity["weight_sha256"]
        assert evaluated["model_config"] == identity["model"]
        assert all(evaluated["compatibility"][key] == CONFIG[key] for key in ("dataset_version", "split_hash"))
        best, latest = (snapshots[key] for key in ("best.pt", "latest.pt"))
        equal = all(best[key] == latest[key] for key in ("tensor_sha256", "model_config"))
        stats_path = archive / "repetitions" / identity["stage"] / "statistics.json"
        config_path = stats_path.with_name("config.json")
        stage_config = json_read(config_path)
        stats = json_read(stats_path)
        by_name = {item["id"].rsplit(".", 2)[-2] + ".pt": item
                   for item in stats["checkpoint_snapshots"]}
        for filename, snapshot in snapshots.items():
            assert all(snapshot[k] == by_name[filename][k] for k in ("step", "sha256"))
        source_fields = ("group_id", "pretrained_source", "resume_checkpoint_id",
                         "resume_checkpoint_sha256", "start_step", "end_step")
        evidence[label] = dict(evaluated=revision["checkpoint_id"], revision=record.name,
                               evaluation_id=revision["evaluation_id"], object_sha256=part["rows_sha256"],
                               condition=identity, best_latest_same_step=best["step"] == latest["step"],
                               best_latest_inference_equal=equal, snapshots=snapshots,
                               training=stage_config["train"],
                               provenance={key: stats.get(key) for key in source_fields})
        assert prediction_keys(identity)[MODEL] == part["key"]
        object_path = archive / "evaluations/objects" / (part["rows_sha256"] + ".json")
        content = json_read(object_path)
        assert object_digest(content) == part["rows_sha256"]
        expected = {(s, z) for s in common["scene_ids"] for z in ZONE_ORDER}
        assert len(content) == len(expected)
        assert {(row["scene_id"], row["zone"]) for row in content} == expected
        assert not any(row["failure"] for row in content)
        rows.extend(dict(model=label, **row) for row in content)
        selected[label] = (path, evaluated["sha256"], part["key"])
    base = evidence["Public"]["snapshots"]["best.pt"]
    for label, (_, step) in STAGES.items():
        if label == "Public":
            continue
        stage = evidence[label]
        lineage = stage["provenance"]
        if step == 1000:
            source = lineage["pretrained_source"]
            assert source["id"] == evidence["Public"]["evaluated"]
            assert (source["sha256"], source["step"]) == (base["sha256"], base["step"])
        else:
            previous = evidence[f"{label[0]}{lineage['start_step']}"]
            assert lineage["group_id"] == previous["provenance"]["group_id"]
            assert lineage["resume_checkpoint_sha256"] == previous["snapshots"]["latest.pt"]["sha256"]
            assert checkpoint(lineage["resume_checkpoint_id"]).parent == selected[f"{label[0]}{lineage['start_step']}"][0].parent
    return evidence, selected, rows, scopes


def archived_prediction(key, scene):
    path = CACHE / (sha256(f"{key}:{scene}:8".encode()).hexdigest() + ".npy")
    return np.load(path, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--phase", choices=("calibrate", "analyze", "holdout", "publish"), required=True)
    args = parser.parse_args()
    out = args.run
    if args.phase == "publish":
        publish(out)
        return
    if args.phase == "calibrate":
        out.mkdir(parents=True, exist_ok=False)
    evidence, selected, rows, scopes = collect()
    if args.phase == "calibrate":
        dump(out / "checkpoint_identity.json", evidence)
        write_csv(out / "archived_rows.csv", rows)
        write_csv(out / "evaluation_scopes.csv", scopes)
        tasks = [(label, *selected[label][:2], "train", i, out) for i in CAL_INDICES for label in CAL_MODELS]
        with ProcessPoolExecutor(args.workers) as pool:
            timing = list(pool.map(predict, tasks))
        write_csv(out / "calibration_inference.csv", timing)
    elif args.phase == "analyze":
        analyze(out, selected, rows, evidence)
    else:
        holdout(out, selected, args.workers)



def population(rows):
    def stats(field):
        values = np.array([row[field] for row in rows if row.get(field) is not None])
        if not len(values):
            return {}
        return {field: float(values.mean()), **{
            f"{field}_p{p}": float(np.percentile(values, p)) for p in (10, 50, 90)
        }}

    valid = [row for row in rows if row["signed_gain"] is not None]
    empty = sum(row["empty_power"] is not None for row in rows)
    reversed_count = sum(row["polarity_reversed"] for row in valid)
    silent_output = sum(row["rms_ratio"] == 0 for row in valid)
    result = dict(active=len(valid), empty=empty, reversed=int(reversed_count),
                  unidentified_zero_output=silent_output,
                  reversal_rate=float(reversed_count / len(valid)) if valid else None)
    for key in ("signed_gain", "rms_ratio", "rms_error", "si_sdr_db", "output_snr_db", "empty_power"):
        result.update(stats(key))
    return result


def archive_analysis(out, rows, evidence):
    combined, zones, pairs = [], [], []
    for label, (_, step) in STAGES.items():
        current = [r for r in rows if r["model"] == label]
        l1 = evidence[label]["training"].get("l1_weight", 0.1)
        tags = dict(model=label, step=step, val_scenes=32, neg_si_sdr_weight=1,
                    l1_weight=l1, empty_power_weight=1)
        combined.append(tags | population(current))
        zones.extend(tags | dict(zone=zone) | population([r for r in current if r["zone"] == zone])
                     for zone in ZONE_ORDER)
    signs = {(r["scene_id"], r["zone"], r["model"]): int(r["polarity_reversed"])
             for r in rows if r["signed_gain"] is not None}
    for a, b in combinations(STAGES, 2):
        for zone in (*ZONE_ORDER, "all"):
            paired = [(signs[s, z, a], signs[s, z, b]) for s, z, model in signs
                      if model == a and (z == zone or zone == "all") and (s, z, b) in signs]
            pairs.append(dict(a=a, b=b, zone=zone, samples=len(paired),
                              both_reversed=sum(x == y == 1 for x, y in paired),
                              reversed_only_a=sum(x > y for x, y in paired),
                              reversed_only_b=sum(y > x for x, y in paired),
                              neither_reversed=sum(x == y == 0 for x, y in paired)))
    write_csv(out / "stage_metrics.csv", combined)
    write_csv(out / "zone_metrics.csv", zones)
    write_csv(out / "polarity_pairs.csv", pairs)
    plot_archive(out, rows, combined, zones, signs)


def plot_archive(out, rows, combined, zones, signs):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    labels = list(STAGES)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), layout="constrained")
    for ax, zone in zip(axes, ZONE_ORDER):
        ax.boxplot([[r["signed_gain"] for r in rows if r["model"] == label and r["zone"] == zone
                     and r["signed_gain"] is not None] for label in labels])
        ax.set_xticks(range(1, len(labels) + 1), labels)
        ax.axhline(0, color="0.5", linewidth=0.8)
        ax.axhline(1, color="0.5", linestyle=":", linewidth=0.8)
        ax.set_ylabel(zone)
    fig.suptitle("Signed target projection by zone | 32 paired validation scenes")
    fig.savefig(out / "signed_gain.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(4, 1, figsize=(13, 9), layout="constrained")
    palette = ["#c64c35", "#3678a8", "#e5e7eb"]
    for ax, zone in zip(axes, ZONE_ORDER):
        ax.imshow([[2 if (scene, zone, label) not in signs else 1-signs[scene, zone, label]
                    for scene in (f"val-{i:06d}" for i in range(32))] for label in labels],
                  cmap=ListedColormap(palette), vmin=0, vmax=2, aspect="auto")
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.set_xticks(range(32), range(32), fontsize=7)
        ax.set_ylabel(zone)
    axes[-1].set_xlabel("Validation scene index")
    axes[0].legend(handles=[Patch(color=c, label=n) for c, n in zip(palette, ("Reversed", "Nonnegative", "Invalid"))],
                   loc="lower left", bbox_to_anchor=(0, 1), ncols=3)
    fig.savefig(out / "polarity_heatmap.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), layout="constrained")
    fields = (("l1_weight", "L1 weight"), ("step", "Checkpoint step"), ("si_sdr_db", "SI-SDR (dB)"),
              ("rms_ratio", "RMS ratio"), ("rms_error", "|RMS gain error| (dB)"),
              ("reversal_rate", "Reversed fraction"), ("output_snr_db", "Output SNR (dB)"),
              ("empty_power", "Empty-zone mean square"))
    for ax, (field, title) in zip(axes.flat, fields):
        ax.bar(labels, [r[field] for r in combined], color="#3678a8")
        ax.tick_params(axis="x", labelrotation=65, labelsize=8)
        ax.set_title(title)
        if field == "empty_power":
            ax.set_yscale("log")
    fig.savefig(out / "ablation.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, zone in zip(axes.flat, ZONE_ORDER):
        for group in ("A", "D"):
            series = [r for r in zones if r["zone"] == zone and r["model"].startswith(group)]
            baseline = next(r for r in zones if r["zone"] == zone and r["model"] == "Public")
            ax.plot([0, *[r["step"] for r in series]], [baseline["rms_ratio"], *[r["rms_ratio"] for r in series]],
                    marker="o", label=group)
        ax.set_title(zone)
        ax.set(xlabel="Fine-tuning steps", ylabel="Mean RMS ratio")
        ax.legend()
    fig.savefig(out / "zone_progress.png", dpi=160)
    plt.close(fig)


def adaptive_gains(m0, output):
    """Ridge in unit-RMS coordinates using only public M0 and raw outputs."""
    y = m0.astype(np.float64)
    y -= y.mean()
    x = output.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(x*x, axis=1))
    eligible = rms > max(1e-8, 0.01 * rms.max())
    coef = np.zeros(len(rms))
    if not eligible.any():
        return coef, dict(eligible=0, condition=None, clipped=0)
    u = x[eligible] / rms[eligible, None]
    gram = u @ u.T / y.size
    system = gram + 0.01 * np.eye(len(gram))
    gain = np.linalg.solve(system, u @ y / y.size) / rms[eligible]
    coef[eligible] = np.clip(gain, -1, 1)
    return coef, dict(eligible=int(eligible.sum()), condition=float(np.linalg.cond(system)),
                      clipped=int((np.abs(gain) > 1).sum()))


def score_waveforms(label, method, scene, output, targets):
    rows = []
    for z, wave, target in zip(ZONE_ORDER, output, targets):
        metrics = amplitude_scores(AMPLITUDE_FIELDS, target, wave)
        rows.append(dict(model=label, method=method, scene_id=scene, zone=z,
                         si_sdr_db=si_sdr(wave, target),
                         empty_power=float(np.mean(wave**2)) if not np.any(target) else None,
                         **metrics))
    return rows


def scale_scores(out, selected, indices, subset, coefficients):
    scores, detail, additive = [], [], []
    for index in indices:
        mix, targets, metadata = scene_data("val", index)
        scene = metadata["scene_id"]
        residual = mix[0].astype(np.float64) - targets.sum(axis=0, dtype=np.float64)
        noise_power = np.mean(residual**2)
        signal_power = np.mean(targets.sum(axis=0, dtype=np.float64)**2)
        measured = int(metadata["snr_db"] is not None)
        additive.append(dict(scene=scene, noisy=measured, residual_power=noise_power,
                             logged_snr_db=metadata["snr_db"],
                             observed_snr_db=10*np.log10(signal_power/noise_power) if measured else None))
        for label in CAL_MODELS:
            raw = (archived_prediction(selected[label][2], scene) if subset == "val32" else
                   np.load(out / f"{label}-{scene}.npy", allow_pickle=False))
            if not np.isfinite(raw).all() or raw.shape != targets.shape:
                raise ValueError(f"Malformed prediction: {label} {scene}")
            start = perf_counter()
            fixed = raw * np.asarray(coefficients[label])[:, None]
            fixed_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            adaptive, diagnostic = adaptive_gains(mix[0], raw)
            restored = raw * adaptive[:, None]
            adaptive_ms = (perf_counter() - start) * 1000
            # Reference access begins here for oracle and evaluation.
            start = perf_counter()
            p = raw.astype(np.float64)
            energy = np.einsum("zt,zt->z", p, p)
            oracle = np.divide(np.einsum("zt,zt->z", p, targets), energy,
                               where=energy > 0, out=np.zeros(4))
            ideal = raw * oracle[:, None]
            oracle_ms = (perf_counter() - start) * 1000
            for method, adjusted, gains, ms in (
                ("raw", raw, np.ones(4), 0), ("fixed", fixed, coefficients[label], fixed_ms),
                ("adaptive", restored, adaptive, adaptive_ms), ("oracle", ideal, oracle, oracle_ms),
            ):
                scores.extend(score_waveforms(label, method, scene, adjusted, targets))
                detail.append(dict(model=label, method=method, scene=scene, milliseconds=ms,
                                   **dict(zip(ZONE_ORDER, gains)),
                                   **(diagnostic if method == "adaptive" else {})))
    write_csv(out / f"{subset}_scale_rows.csv", scores)
    write_csv(out / f"{subset}_scale_details.csv", detail)
    write_csv(out / f"{subset}_m0_relation.csv", additive)

    summary = []
    for label in CAL_MODELS:
        for method in ("raw", "fixed", "adaptive", "oracle"):
            durations = [r["milliseconds"] for r in detail if r["model"] == label and r["method"] == method]
            for zone in ("all", *ZONE_ORDER):
                current = [r for r in scores if r["model"] == label and r["method"] == method
                           and (zone == "all" or r["zone"] == zone)]
                summary.append(dict(model=label, method=method, zone=zone, scenes=len(indices),
                                    p50_ms=float(np.median(durations)),
                                    p90_ms=float(np.percentile(durations, 90)), **population(current)))
    write_csv(out / f"{subset}_scale_summary.csv", summary)
    plot_scale(out, subset, summary)
    return scores, summary


def fit_fixed(out):
    output, evidence = {}, {}
    for label in CAL_MODELS:
        cross, energy = np.zeros(4), np.zeros(4)
        scenes = []
        for index in CAL_INDICES:
            _, target, metadata = scene_data("train", index)
            scene = metadata["scene_id"]
            raw = np.load(out / f"{label}-{scene}.npy", allow_pickle=False).astype(np.float64)
            cross += np.einsum("zt,zt->z", raw, target)
            energy += np.einsum("zt,zt->z", raw, raw)
            scenes.append(scene)
        output[label] = np.divide(cross, energy, out=np.zeros(4), where=energy > 0).tolist()
        evidence[label] = dict(scenes=scenes, gains=output[label], cross=cross.tolist(), energy=energy.tolist())
    _, tasks, _ = condition(ROOT, DATA, CONFIG, "train", CAL_INDICES.start, len(CAL_INDICES), 8)
    dump(out / "calibration.json", dict(
        split_hash=CONFIG["split_hash"], models=evidence, zone_order=ZONE_ORDER,
        train_shards={p.name: file_sha(p) for p in tasks},
        adaptive=dict(ridge=0.01, relative_output_rms_floor=0.01, absolute_output_rms_floor=1e-8,
                      gain_cap=1, mixture_channel="M0"),
        holdout=dict(first="val-000032", last="val-000159", rule=(
            "Any deployable method improves mean absolute RMS error, reversal rate and output SNR "
            "with SI-SDR loss under 0.2 dB and no increase in mean empty-zone power."
        )),
    ))
    return output


def verify_cached_predictions(selected, rows):
    archive = {(r["model"], r["scene_id"], r["zone"]): r for r in rows}
    for index in range(32):
        _, targets, meta = scene_data("val", index)
        scene = meta["scene_id"]
        for label, (_, _, key) in selected.items():
            prediction = archived_prediction(key, scene)
            if prediction.shape != targets.shape or not np.isfinite(prediction).all():
                raise ValueError(f"Malformed prediction: {label} {scene}")
            for row in score_waveforms(label, "raw", scene, prediction, targets):
                previous = archive[label, scene, row["zone"]]
                for field in ("si_sdr_db", "rms_ratio", "signed_gain", "polarity_reversed",
                              "empty_power", "output_snr_db"):
                    a, b = previous[field], row[field]
                    equal = a is b if a is None or b is None else np.isclose(a, b, atol=1e-6, rtol=1e-6)
                    if not equal:
                        raise ValueError(f"Cached score drift: {label} {scene} {row['zone']} {field}")


def analyze(out, selected, rows, evidence):
    verify_cached_predictions(selected, rows)
    dump(out / "checkpoint_identity.json", evidence)
    archive_analysis(out, rows, evidence)
    loss_sweep(out, selected)
    fixed = fit_fixed(out)
    _, summary = scale_scores(out, selected, range(32), "val32", fixed)
    eligible = []
    for model in CAL_MODELS:
        base, fixed, adaptive, _ = [r for r in summary if r["model"] == model and r["zone"] == "all"]
        for candidate in (fixed, adaptive):
            if (candidate["rms_error"] < base["rms_error"] and
                candidate["reversal_rate"] < base["reversal_rate"] and
                candidate["output_snr_db"] > base["output_snr_db"] and
                candidate["si_sdr_db"] > base["si_sdr_db"] - 0.2 and
                candidate["empty_power"] <= base["empty_power"]):
                eligible.append([model, candidate["method"]])
    dump(out / "holdout_gate.json", eligible)


def holdout(out, selected, workers):
    if not json_read(out / "holdout_gate.json"):
        return
    indices = range(32, 160)
    common, _, version = condition(ROOT, DATA, CONFIG, "val", indices.start, len(indices), 8)
    dump(out / "holdout_condition.json", common | {"neural_version": version})
    cached = set()
    for record in sorted((PUBLIC / "evaluations").glob("EVAL*/*.json")):
        revision = json_read(record)
        identity = revision["identity"]
        part = revision["parts"].get(MODEL)
        if (not part or identity["weight_sha256"] != selected["Public"][1] or
                identity["neural_version"] != version or
                any(identity[key] != val for key, val in common.items()
                    if key not in {"scene_ids", "shard_sha256"})):
            continue
        if part["key"] != prediction_keys(identity)[MODEL]:
            raise ValueError("Public holdout cache identity mismatch")
        for index in indices:
            scene = f"val-{index:06d}"
            if (index in cached or identity["shard_sha256"].get(scene) != common["shard_sha256"][scene]
                    or scene not in identity["scene_ids"]):
                continue
            try:
                raw = archived_prediction(part["key"], scene)
            except FileNotFoundError:
                continue
            np.save(out / f"Public-{scene}.npy", raw, allow_pickle=False)
            cached.add(index)
    dump(out / "holdout_cache.json", sorted(cached))
    tasks = [(label, *selected[label][:2], "val", i, out) for i in indices for label in CAL_MODELS
             if label != "Public" or i not in cached]
    timing = []
    with ProcessPoolExecutor(workers) as pool:
        for event in pool.map(predict, tasks):
            timing.append(event)
            print(event, flush=True)
    write_csv(out / "holdout_inference.csv", timing)
    frozen = json_read(out / "calibration.json")["models"]
    scale_scores(out, selected, indices, "val128_holdout", {k: v["gains"] for k, v in frozen.items()})


def loss_sweep(out, selected):
    from unittest.mock import patch

    import matplotlib.pyplot as plt

    from zonepick.training import spatialnet
    from zonepick.training.components import combined_loss

    torch.set_num_threads(1)
    default = spatialnet.LOSS_EPSILON
    epsilons = (1e-12, default, 1e-8)
    magnitudes = np.unique(np.r_[np.geomspace(1e-8, 2, 81), 0.01, 0.04, 0.08, 0.1, 1])
    gains = np.r_[-magnitudes[::-1], 0, magnitudes]
    results = []
    for z, zone in enumerate(ZONE_ORDER):
        for index in range(32):
            _, targets, meta = scene_data("val", index)
            target = torch.from_numpy(targets[z])
            if target.var(unbiased=False) > 1e-8:
                break
        scene = meta["scene_id"]
        for label in CAL_MODELS:
            raw = torch.from_numpy(archived_prediction(selected[label][2], scene)[z].copy())
            signed = amplitude_scores(("signed_gain",), targets[z], raw.numpy())["signed_gain"]
            for epsilon in epsilons:
                with patch.object(spatialnet, "LOSS_EPSILON", epsilon):
                    for value in gains:
                        gain = torch.tensor(value, dtype=torch.float32, requires_grad=True)
                        estimate = gain * raw
                        _, components = spatialnet.fixed_zone_loss_components(estimate, target, 1)
                        l1 = components["reconstruction_l1"]
                        _, parts = combined_loss(estimate, target, [
                            dict(id="negative_snr", region="active", weight=1)])
                        losses = dict(negative_si_sdr=components["negative_si_sdr"], l1=l1,
                                      normalized_l1=l1 / target.abs().mean().clamp_min(epsilon),
                                      negative_snr=parts["loss_0_negative_snr"])
                        for name, loss in losses.items():
                            gradient, = torch.autograd.grad(loss, gain, retain_graph=True)
                            results.append(dict(model=label, scene=scene, zone=zone, raw_signed_gain=signed,
                                                epsilon=epsilon, gain=float(value), loss_name=name,
                                                value=float(loss.detach()), gradient=float(gradient)))
    write_csv(out / "loss_sweep.csv", results)
    for label in CAL_MODELS:
        fig, axes = plt.subplots(4, 4, figsize=(14, 10), layout="constrained")
        names = ("negative_si_sdr", "l1", "normalized_l1", "negative_snr")
        for row, zone in zip(axes, ZONE_ORDER):
            for ax, name in zip(row, names):
                for epsilon in epsilons if name in {"negative_si_sdr", "negative_snr"} else (default,):
                    points = [r for r in results if r["model"] == label and r["zone"] == zone
                              and r["loss_name"] == name and r["epsilon"] == epsilon]
                    ax.plot([r["gain"] for r in points], [r["gradient"] for r in points],
                            label=f"{epsilon:.0e}")
                ax.set_xscale("symlog", linthresh=1e-6)
                ax.set_yscale("symlog", linthresh=0.01)
                ax.axhline(0, color="0.7", linewidth=0.7)
                ax.set_title(f"{zone} | {name}", fontsize=9)
        axes[0, 0].legend(title="epsilon", fontsize=8)
        fig.supxlabel("Multiplier on frozen raw waveform")
        fig.supylabel("Loss derivative with respect to multiplier")
        fig.suptitle(f"{label} | Scalar loss gradient on real waveforms")
        fig.savefig(out / f"loss_gradients_{label}.png", dpi=160)
        plt.close(fig)



def plot_scale(out, subset, summary):
    import matplotlib.pyplot as plt

    fields = (("rms_ratio", "RMS ratio"), ("rms_error", "|RMS error| (dB)"),
              ("reversal_rate", "Reversed fraction"), ("si_sdr_db", "SI-SDR (dB)"),
              ("output_snr_db", "Output SNR (dB)"), ("empty_power", "Empty-zone mean square"))
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    for ax, (key, title) in zip(axes.flat, fields):
        for i, label in enumerate(CAL_MODELS):
            rows = [r for r in summary if r["model"] == label and r["zone"] == "all"]
            ticks = np.arange(len(rows))
            ax.bar(ticks + (i - 0.5)*0.36, [r[key] for r in rows], 0.36, label=label)
            ax.set_xticks(ticks, [r["method"] for r in rows])
        ax.set_title(title)
        if key == "empty_power":
            ax.set_yscale("symlog", linthresh=1e-8)
    axes[0, 0].legend()
    fig.suptitle(f"Frozen waveform scale recovery | {subset}")
    fig.savefig(out / f"{subset}_scale.png", dpi=160)
    plt.close(fig)


def publish(out):
    """Seal the public metrics via the central exporter and attach diagnostic plots and evidence."""
    from datetime import datetime
    import os
    import platform
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory
    from zoneinfo import ZoneInfo

    from zonepick.experiments import export_run, seal_run

    def csv_rows(name):
        with (out / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    subsets = ["val32"]
    if json_read(out / "holdout_gate.json"):
        subsets.append("val128_holdout")
    protocol = "four-zone-development-v1"
    split_counts = {"train_calibration": len(CAL_INDICES), "val": 32}
    if len(subsets) > 1:
        split_counts["val_holdout"] = 128
    public = out / "publication"
    public.mkdir(exist_ok=False)
    loss = csv_rows("loss_sweep.csv")
    for subset in subsets:
        plot_scale(out, subset, [{key: (float(value) if key not in {"model", "method", "zone"}
                                      and value else value) for key, value in row.items()}
                                 for row in csv_rows(f"{subset}_scale_summary.csv")])
    metadata = dict(
        run_id=out.name, date=datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat(),
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        dataset_version="small_v2", split_hash=CONFIG["split_hash"], evaluation_protocol=protocol,
        mic_counts=[8], algorithms={MODEL: {}}, model={"name": MODEL, "mic_count": 8}, checkpoint=None,
        seed=None, environment={"torch": str(torch.__version__), "numpy": np.__version__,
                                "machine": platform.machine(), "device": "cpu"},
        training_steps=None, splits=split_counts, status="completed", development_validation=True,
    )
    dump(public / "metadata.json", metadata)
    calibration = json_read(out / "calibration.json")
    dump(public / "config.json", dict(
        experiment_id=ARCHIVE.name.removesuffix("_research"), display_id="EXP-0010",
        reference=CONFIG["evaluation_protocol"], range_start=0,
        calibration_scenes=calibration["models"]["Public"]["scenes"],
        adaptive=calibration["adaptive"], loss_epsilons=sorted({float(row["epsilon"]) for row in loss}),
        holdout_start=32 if len(subsets) > 1 else None,
    ))
    dump(public / "statistics.json", dict(holdout_gate=json_read(out / "holdout_gate.json"),
                                         stage_count=len(STAGES), split_counts=split_counts))
    write_csv(public / "summary.csv", [
        *[dict(subset="val32", method="raw", **row) for row in csv_rows("stage_metrics.csv")],
        *[dict(subset=subset, **row) for subset in subsets
          for row in csv_rows(f"{subset}_scale_summary.csv") if row["zone"] == "all" and row["method"] != "raw"],
        *[dict(subset=subset, **row) for subset in subsets if subset != "val32"
          for row in csv_rows(f"{subset}_scale_summary.csv") if row["zone"] == "all" and row["method"] == "raw"],
    ])
    write_csv(public / "per_zone_metrics.csv", [
        *[dict(subset="val32", method="raw", **row) for row in csv_rows("zone_metrics.csv")],
        *[dict(subset=subset, **row) for subset in subsets
          for row in csv_rows(f"{subset}_scale_summary.csv") if row["zone"] != "all"
          and (subset != "val32" or row["method"] != "raw")],
    ])
    fields = ("model", "scene_id", "zone", "si_sdr_db", "signed_gain", "rms_ratio", "rms_error",
              "polarity_reversed", "output_snr_db", "empty_power")
    write_csv(public / "per_scene_metrics.csv", [
        *[dict(subset="val32", method="raw", **{key: row[key] for key in fields})
          for row in csv_rows("archived_rows.csv")],
        *[dict(subset=subset, method=row["method"], **{key: row[key] for key in fields}) for subset in subsets
          for row in csv_rows(f"{subset}_scale_rows.csv") if subset != "val32" or row["method"] != "raw"],
    ])
    seal_run(public)
    export_run(public, ROOT / "experiments", "neural", "research",
               experiment_id=ARCHIVE.name.removesuffix("_research"),
               allow_comparison=True)
    names = ("checkpoint_identity.json", "evaluation_scopes.csv", "calibration.json",
             "calibration_inference.csv", "holdout_gate.json", "polarity_pairs.csv",
             "signed_gain.png", "polarity_heatmap.png", "ablation.png", "zone_progress.png")
    supplemental = [*names, *[f"loss_gradients_{label}.png" for label in CAL_MODELS]]
    for subset in subsets:
        supplemental.extend(f"{subset}_{name}" for name in ("scale.png", "scale_details.csv", "m0_relation.csv"))
    if len(subsets) > 1:
        supplemental.extend(("holdout_condition.json", "holdout_cache.json", "holdout_inference.csv"))
    destination = ARCHIVE / "diagnostics" / out.name
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".diagnosis-", dir=destination.parent) as directory:
        staged = Path(directory) / "publish"
        staged.mkdir()
        for name in supplemental:
            shutil.copyfile(out / name, staged / name)
        for label in CAL_MODELS:
            write_csv(staged / f"loss_sweep_{label}.csv", [row for row in loss if row["model"] == label])
        dump(staged / "manifest.json", {p.name: file_sha(p) for p in sorted(staged.iterdir())})
        os.rename(staged, destination)


if __name__ == "__main__":
    main()
