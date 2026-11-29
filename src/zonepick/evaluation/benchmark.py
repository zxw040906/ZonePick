"""Score fixed-zone estimates on the shared development M0 reference."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

import h5py
import numpy as np

from zonepick.algorithms import AlgorithmInput, Region, get_algorithm
from zonepick.datasets.generate import create_run
from zonepick.evaluation import si_sdr
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.car_geometry import LAYOUT_SIZES, load_car_geometry


def _align(output, geometry, layout, zone, rate):
    selected = layout.channel_ids[layout.reference_channel]
    if selected == "M0":
        return output
    point = np.asarray(geometry.zones.representative(zone))
    origin = layout.microphone_positions[layout.reference_channel]
    shift = (np.linalg.norm(point - geometry.microphones[0]) - np.linalg.norm(point - origin)) * rate / 343.0
    indices = np.arange(len(output))
    return np.interp(indices - shift, indices, output, left=0, right=0)


def classical_estimates(algorithm, mixture, geometry, layout, rate):
    estimates = []
    for zone in ZONE_ORDER:
        point = geometry.zones.representative(zone)
        inp = AlgorithmInput(mixture.copy(), rate, np.array(layout.microphone_positions),
                             layout.reference_channel, Region(np.array(point[:2]), 0.1, point[2]))
        out = np.asarray(algorithm.enhance(inp))
        if out.shape != (mixture.shape[-1],) or not np.isfinite(out).all():
            raise ValueError("Invalid estimate")
        estimates.append(_align(out, geometry, layout, zone, rate))
    return np.asarray(estimates)


def _records(task):
    path, rate, algorithms, mic_counts, limit, checkpoint = task
    geometry = load_car_geometry()
    plugins = {name: get_algorithm(name, **params) for name, params in algorithms.items()}
    if any(plugin.kind == "oracle" for plugin in plugins.values()):
        raise ValueError("Oracle cannot enter the ordinary benchmark")
    if checkpoint:
        import torch
        from zonepick.training.train import load_model
        torch.set_num_threads(1)
        model, _ = load_model(checkpoint)
    output = []
    with h5py.File(path) as store:
        for index in range(min(len(store["metadata"]), limit)):
            metadata = json.loads(store["metadata"][index])
            master, target = store["mixture"][index], store["reference"][index]
            reference = target.astype("float64")
            reference -= reference.mean(axis=1, keepdims=True)
            gram = reference @ reference.T
            inv = np.linalg.pinv(gram, rcond=1e-8)
            for count in mic_counts:
                layout = geometry.layout(count)
                mix = layout.select(master)
                baseline = classical_estimates(plugins["identity"], mix, geometry, layout, rate)
                for name in [*plugins, *(["neural_baseline_v0"] if checkpoint else [])]:
                    plugin = plugins.get(name)
                    start = perf_counter()
                    error = None
                    try:
                        if plugin is None:
                            with torch.inference_mode():
                                estimates = model(torch.from_numpy(mix[None]))[0].numpy()
                            if not np.isfinite(estimates).all():
                                raise ValueError("Nonfinite neural output")
                        else:
                            estimates = classical_estimates(plugin, mix, geometry, layout, rate)
                    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                        error = type(exc).__name__
                        estimates = [None] * 4
                    elapsed = perf_counter() - start
                    for k, zone in enumerate(ZONE_ORDER):
                        estimate = estimates[k]
                        score, gain, residual, coupling = None, None, None, [None] * 4
                        if estimate is not None:
                            score = si_sdr(estimate, target[k])
                            centered = estimate - estimate.mean()
                            coefficients = inv @ (reference @ centered)
                            gain = float(coefficients[k])
                            residual = float(np.mean(estimate ** 2)) if not target[k].any() else None
                            coupling = (coefficients ** 2).tolist()
                        base = si_sdr(baseline[k], target[k])
                        output.append(dict(
                            scene_id=metadata["scene_id"], zone=zone, algorithm=name, mic_count=count,
                            snr_db=metadata["snr_db"], si_sdr_db=score,
                            si_sdri_db=score-base if score is not None and base is not None else None,
                            rtf=elapsed * rate / mix.shape[-1], target_gain=gain,
                            empty_power=residual, failure=error,
                            **{f"coupling_{z}": val for z, val in zip(ZONE_ORDER, coupling)},
                        ))
    return output


def evaluate(dataset, *, split="test", workers=1, mic_counts=LAYOUT_SIZES, algorithms=None,
             limit=None, checkpoint=None):
    dataset = Path(dataset)
    info = json.loads((dataset / "dataset_info.json").read_text())
    config = info["config"]
    counts, rate = config["counts"], config["sample_rate"]
    overrides = {"identity": {}, **(algorithms or {"das": {}, "mvdr": {}})}
    algorithms = {name: get_algorithm(name, **params).parameters() for name, params in overrides.items()}
    model_info, checkpoint_info, environment = None, None, None
    if checkpoint:
        import torch
        from zonepick.training.train import load_model
        _, state = load_model(checkpoint)
        model_info = state["model_config"]
        if tuple(mic_counts) != (model_info["mic_count"],):
            raise ValueError("Evaluation microphone count must match the checkpoint")
        if any(state["compatibility"][key] != config[key] for key in ("dataset_version", "split_hash")):
            raise ValueError("Checkpoint and dataset split differ")
        path = Path(checkpoint)
        checkpoint_info = {"id": f"{path.parent.name}.{path.name}",
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        algorithms["neural_baseline_v0"] = model_info
        environment = {"torch": str(torch.__version__)}
    paths = sorted((dataset / split).glob("*.h5"))
    if not paths or split not in counts or workers < 1:
        raise ValueError("No shards or invalid evaluation workers")
    remaining = counts[split] if limit is None else min(limit, counts[split])
    tasks = []
    for path in paths:
        if remaining <= 0:
            break
        count = min(remaining, config["shard_size"])
        tasks.append((path, rate, overrides, mic_counts, count, checkpoint))
        remaining -= count
    if remaining:
        raise ValueError("Dataset is missing expected shards")
    executor = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with executor as pool:
        batches = pool.map(_records, tasks) if pool else map(_records, tasks)
        rows = [row for batch in batches for row in batch]
    if not rows:
        raise ValueError("No evaluation measurements")

    def aggregate(group):
        result = dict(rows=len(group), failures=sum(row["failure"] is not None for row in group))
        for field in ("si_sdr_db", "si_sdri_db", "rtf", "target_gain", "empty_power"):
            data = [row[field] for row in group if row[field] is not None]
            result[field] = float(np.mean(data)) if data else None
            if field in ("si_sdr_db", "si_sdri_db"):
                result[f"{field}_median"] = float(np.median(data)) if data else None
                result[f"{field}_count"] = len(data)
        return result

    summary, zones, matrix = [], [], {}
    for name in algorithms:
        for count in mic_counts:
            selected = [row for row in rows if row["algorithm"] == name and row["mic_count"] == count]
            summary.append(dict(algorithm=name, mic_count=count, **aggregate(selected)))
            values = []
            for zone in ZONE_ORDER:
                group = [row for row in selected if row["zone"] == zone]
                zones.append(dict(algorithm=name, mic_count=count, zone=zone, **aggregate(group)))
                usable = [[row[f"coupling_{z}"] for z in ZONE_ORDER] for row in group if row["failure"] is None]
                if usable:
                    values.append(np.mean(usable, axis=0).tolist())
            if len(values) == 4:
                matrix[f"{name}_{count}MIC"] = dict(metric="mean_squared_projection_coefficient", values=values)
    config = dict(config, dataset_code_commit=config["code_commit"],
                  code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  evaluation_protocol="four-zone-development-v1", reference=config["evaluation_protocol"],
                  evaluation_split=split, evaluation_limit=limit, workers=workers,
                  alignment="representative_point_tdoa", resolved_algorithms=algorithms)
    stats = dict(scenes=len({row["scene_id"] for row in rows}), failed_rows=sum(bool(row["failure"]) for row in rows))
    tables = {"summary.csv": summary, "per_zone_metrics.csv": zones, "per_scene_metrics.csv": rows}
    location = create_run(config, "evaluation", algorithms, statistics=stats, tables=tables,
                          mic_counts=mic_counts, crosstalk=matrix, model=model_info,
                          checkpoint=checkpoint_info, environment=environment)
    return {"run": str(location), **stats, "summary": summary}
