"""以开发数据的公共 M0 参考评价固定四区输出。"""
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
from zonepick.evaluation.metrics import aggregate as metric_distribution
from zonepick.datasets.generate import create_run
from zonepick.evaluation import si_sdr
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.car_geometry import LAYOUT_SIZES, geometry_for_scene


def _align(output, geometry, layout, zone, rate):
    selected = layout.channel_ids[layout.reference_channel]
    if selected == "M0":
        return output
    point = np.asarray(geometry.zones.representative(zone))
    origin = layout.microphone_positions[layout.reference_channel]
    # 用公开代表点估算参考麦到 M0 的时延差，补偿时不读取真实声源位置。
    shift = (np.linalg.norm(point - geometry.microphones[0]) - np.linalg.norm(point - origin)) * rate / 343.0
    indices = np.arange(len(output))
    return np.interp(indices - shift, indices, output, left=0, right=0)


def classical_estimates(algorithm, mixture, geometry, layout, rate, *, align=True):
    estimates = []
    for zone in ZONE_ORDER:
        point = geometry.zones.representative(zone)
        inp = AlgorithmInput(mixture.copy(), rate, np.array(layout.microphone_positions),
                             layout.reference_channel, Region(np.array(point[:2]), 0.1, point[2]))
        out = np.asarray(algorithm.enhance(inp))
        if out.shape != (mixture.shape[-1],) or not np.isfinite(out).all():
            raise ValueError("Invalid estimate")
        estimates.append(_align(out, geometry, layout, zone, rate) if align else out)
    return np.asarray(estimates)


def _records(task):
    path, rate, algorithms, mic_counts, limit, checkpoint, perceptual, native = task
    plugins = {name: get_algorithm(name, **params) for name, params in algorithms.items()}
    if any(plugin.kind == "oracle" for plugin in plugins.values()):
        raise ValueError("Oracle cannot enter the ordinary benchmark")
    if checkpoint:
        import torch
        from zonepick.training.train import load_model
        torch.set_num_threads(1)
        model, state = load_model(checkpoint)
        model_name = state["model_config"].get("name", "neural_baseline_v0")
    if perceptual:
        from pesq import pesq
        from pystoi import stoi
    output = []
    with h5py.File(path) as store:
        for index in range(min(len(store["metadata"]), limit)):
            metadata = json.loads(store["metadata"][index])
            geometry = geometry_for_scene(metadata)
            master = store["mixture"][index]
            target = store["reference_m9" if native else "reference"][index]
            reference = target.astype("float64")
            reference -= reference.mean(axis=1, keepdims=True)
            # 联合估计各区参考的投影系数。空区可能导致矩阵秩亏，使用伪逆求解。
            gram = reference @ reference.T
            inv = np.linalg.pinv(gram, rcond=1e-8)
            for count in mic_counts:
                layout = geometry.layout(count)
                mix = layout.select(master)
                baseline = classical_estimates(plugins["identity"], mix, geometry, layout, rate, align=not native)
                for name in [*plugins, *([model_name] if checkpoint else [])]:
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
                            estimates = classical_estimates(plugin, mix, geometry, layout, rate, align=not native)
                    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                        error = type(exc).__name__
                        estimates = [None] * 4
                    elapsed = perf_counter() - start
                    for k, zone in enumerate(ZONE_ORDER):
                        estimate = estimates[k]
                        score, gain, residual, coupling = None, None, None, [None] * 4
                        wideband_pesq, intelligibility, multi_sir, perceptual_error = None, None, None, None
                        if estimate is not None:
                            score = si_sdr(estimate, target[k])
                            centered = estimate - estimate.mean()
                            coefficients = inv @ (reference @ centered)
                            gain = float(coefficients[k])
                            residual = float(np.mean(estimate ** 2)) if not target[k].any() else None
                            coupling = (coefficients ** 2).tolist()
                            desired = coefficients[k] * reference[k]
                            interference = coefficients @ reference - desired
                            target_power = np.dot(desired, desired)
                            interference_power = np.dot(interference, interference)
                            if min(target_power, interference_power) > 0:
                                multi_sir = float(10 * np.log10(target_power / interference_power))
                            if perceptual and target[k].any() and estimate.any():
                                try:
                                    intelligibility = float(stoi(target[k], estimate, rate))
                                    wideband_pesq = float(pesq(rate, target[k], estimate, "wb"))
                                except (ValueError, RuntimeError, ArithmeticError) as exc:
                                    perceptual_error = type(exc).__name__
                        base = si_sdr(baseline[k], target[k])
                        output.append(dict(
                            scene_id=metadata["scene_id"], zone=zone, algorithm=name, mic_count=count,
                            snr_db=metadata["snr_db"], si_sdr_db=score,
                            si_sdri_db=score-base if score is not None and base is not None else None,
                            rtf=elapsed * rate / mix.shape[-1], target_gain=gain,
                            empty_power=residual, multi_sir_db=multi_sir, failure=error,
                            **({"stoi": intelligibility, "pesq_wb": wideband_pesq,
                                "perceptual_error": perceptual_error} if perceptual else {}),
                            **{f"coupling_{z}": val for z, val in zip(ZONE_ORDER, coupling)},
                        ))
    return output


def evaluate(dataset, *, split="test", workers=1, mic_counts=LAYOUT_SIZES, algorithms=None,
             limit=None, checkpoint=None, perceptual=False, native=False, publication_run=None):
    if native and (tuple(mic_counts) != (2,) or checkpoint):
        raise ValueError("Native M9 evaluation requires 2 MIC classical algorithms")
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
        algorithms[model_info.get("name", "neural_baseline_v0")] = model_info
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
        tasks.append((path, rate, overrides, mic_counts, count, checkpoint, perceptual, native))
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
        fields = ("si_sdr_db", "si_sdri_db", "rtf", "target_gain", "empty_power", "multi_sir_db")
        for field in (*fields, *(("stoi", "pesq_wb") if perceptual else ())):
            data = [row[field] for row in group if row[field] is not None]
            result[field] = float(np.mean(data)) if data else None
            if field in ("si_sdr_db", "si_sdri_db"):
                result[f"{field}_median"] = float(np.median(data)) if data else None
                result[f"{field}_count"] = len(data)
                result[f"{field}_std"] = metric_distribution(data)["std"]
                for quantile in (10, 90):
                    result[f"{field}_p{quantile}"] = float(np.percentile(data, quantile)) if data else None
        return result

    summary, zones, matrix, paired = [], [], {}, {}
    for name in algorithms:
        top = mic_counts[0]
        baseline = {(row["scene_id"], row["zone"]): row["si_sdr_db"] for row in rows
                    if row["algorithm"] == name and row["mic_count"] == top and row["si_sdr_db"] is not None}
        for count in mic_counts:
            selected = [row for row in rows if row["algorithm"] == name and row["mic_count"] == count]
            summary.append(dict(algorithm=name, mic_count=count, **aggregate(selected)))
            differences = {}
            for row in selected:
                key = row["scene_id"], row["zone"]
                if key in baseline and row["si_sdr_db"] is not None:
                    differences.setdefault(key[0], []).append(row["si_sdr_db"] - baseline[key])
            paired[f"{name}_{count}_vs_{top}MIC"] = metric_distribution(
                [np.mean(values) for values in differences.values() if values])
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
                  evaluation_protocol="four-zone-native-M9-v1" if native else "four-zone-development-v1",
                  reference="physical-M9-reverberant-v1" if native else config["evaluation_protocol"],
                  evaluation_split=split, evaluation_limit=limit, workers=workers,
                  alignment="native" if native else "representative_point_tdoa", resolved_algorithms=algorithms, perceptual=perceptual)
    stats = dict(scenes=len({row["scene_id"] for row in rows}), failed_rows=sum(bool(row["failure"]) for row in rows))
    stats["paired_scene_si_sdr_differences_db"] = paired
    tables = {"summary.csv": summary, "per_zone_metrics.csv": zones, "per_scene_metrics.csv": rows}
    location = create_run(config, "evaluation", algorithms, statistics=stats, tables=tables,
                          mic_counts=mic_counts, crosstalk=matrix, model=model_info,
                          checkpoint=checkpoint_info, environment=environment, publication_run=publication_run)
    return {"run": str(location), **stats, "summary": summary}
