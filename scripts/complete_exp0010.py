"""Fit and evaluate the EXP-0010 A12000 fixed-gain baseline using frozen waveforms."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import csv
import json
from pathlib import Path
import subprocess
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import torch

import diagnose_exp0010 as study
from zonepick.calibration import ALGORITHM, BINDINGS, apply_zone_gains, fit_zone_gains, validate_calibration
from zonepick.experiments import export_run, seal_run

BASE_RUN = "exp0010-cpu-20261207T052359-0563995"
LABEL = "A12000"


def profile_for(record, train, gains):
    identity = record["condition"]
    profile = dict(algorithm=ALGORITHM, checkpoint_id=record["evaluated"],
                   binding={key: identity[key] for key in BINDINGS},
                   zone_order=list(study.ZONE_ORDER), train_scene_ids=train["scene_ids"],
                   train_shard_sha256=train["shard_sha256"], gains=gains)
    validate_calibration(profile, identity)
    return profile


def measure(out, selected, profile):
    key = selected[LABEL][2]
    rows, summaries, timing = [], [], []
    for subset, indices in (("val32", range(32)), ("val128_holdout", range(32, 160))):
        for index in indices:
            _, target, metadata = study.scene_data("val", index)
            scene = metadata["scene_id"]
            raw = (study.archived_prediction(key, scene) if subset == "val32" else
                   np.load(out / f"{LABEL}-{scene}.npy", allow_pickle=False))
            start = perf_counter()
            fixed = apply_zone_gains(raw, profile["gains"])
            timing.append(dict(subset=subset, scene=scene, fixed_ms=(perf_counter() - start) * 1000))
            for method, prediction in (("raw", raw), ("fixed", fixed)):
                rows.extend(dict(subset=subset, **row) for row in
                            study.score_waveforms(LABEL, method, scene, prediction, target))
        for method in ("raw", "fixed"):
            for zone in ("all", *study.ZONE_ORDER):
                current = [row for row in rows if row["subset"] == subset and row["method"] == method
                           and (zone == "all" or row["zone"] == zone)]
                durations = [t["fixed_ms"] for t in timing if t["subset"] == subset] if method == "fixed" else [0]
                summaries.append(dict(subset=subset, model=LABEL, method=method, zone=zone, scenes=len(indices),
                                      p50_ms=float(np.median(durations)),
                                      p90_ms=float(np.percentile(durations, 90)), **study.population(current)))
    return rows, summaries, timing


def compare_d12000(rows):
    original = study.ARCHIVE / "repetitions" / BASE_RUN / "per_scene_metrics.csv"
    with original.open(newline="") as stream:
        baseline = {(r["scene_id"], r["zone"]): r for r in csv.DictReader(stream)
                    if r["subset"] == "val128_holdout" and r["model"] == "D12000" and r["method"] == "fixed"}
    summary = {}
    for metric in ("si_sdr_db", "output_snr_db", "rms_error", "empty_power"):
        deltas = {}
        for row in rows:
            if row["subset"] != "val128_holdout" or row["method"] != "fixed":
                continue
            before = baseline[row["scene_id"], row["zone"]][metric]
            after = row[metric]
            if before != "" and after is not None:
                deltas.setdefault(row["scene_id"], []).append(after - float(before))
        paired = np.array([np.mean(deltas[scene]) for scene in sorted(deltas)])
        rng = np.random.default_rng(42)
        means = rng.choice(paired, size=(10000, len(paired))).mean(axis=1)
        summary[metric] = dict(scenes=len(paired), mean_delta=float(paired.mean()),
                               bootstrap_95=np.quantile(means, [0.025, 0.975]).tolist())
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--profiles", action="store_true", help="Write repository calibration configurations")
    parser.add_argument("--publish", action="store_true", help="Seal and export EXP-0010 measurements")
    args = parser.parse_args()
    out = args.run
    out.mkdir(parents=True, exist_ok=True)
    evidence, selected, _, _ = study.collect()
    train, _, _ = study.condition(study.ROOT, study.DATA, study.CONFIG, "train", 0, 16, 8)
    heldout, _, _ = study.condition(study.ROOT, study.DATA, study.CONFIG, "val", 32, 128, 8)
    prior = study.json_read(study.ARCHIVE / "diagnostics" / BASE_RUN / "calibration.json")
    old_holdout = study.json_read(study.ARCHIVE / "diagnostics" / BASE_RUN / "holdout_condition.json")
    if any(old_holdout[key] != value for key, value in heldout.items()):
        raise ValueError("Holdout condition differs from the original comparison")
    old_shards = set(prior["train_shards"].values())
    if (set(train["shard_sha256"].values()) != old_shards or
            any(item["scenes"] != train["scene_ids"] for item in prior["models"].values())):
        raise ValueError("Calibration subset differs from the original comparison")
    path, sha, _ = selected[LABEL]
    tasks = [(LABEL, path, sha, split, i, out)
             for split, indices in (("train", range(16)), ("val", range(32, 160))) for i in indices
             if not (out / f"{LABEL}-{split}-{i:06d}.npy").is_file()]
    if tasks:
        with ProcessPoolExecutor(args.workers) as pool:
            study.write_csv(out / "inference.csv", list(pool.map(study.predict, tasks)))

    def examples():
        for index in study.CAL_INDICES:
            _, target, meta = study.scene_data("train", index)
            yield np.load(out / f"{LABEL}-{meta['scene_id']}.npy", allow_pickle=False), target

    gains, cross, energy = fit_zone_gains(examples())
    profile = profile_for(evidence[LABEL], train, gains.tolist())
    profiles = {label: profile_for(evidence[label], train, data["gains"])
                for label, data in prior["models"].items()} | {LABEL: profile}
    if args.profiles:
        directory = study.ROOT / "configs/calibration"
        directory.mkdir(exist_ok=True)
        for config in profiles.values():
            destination = directory / (config["binding"]["weight_sha256"] + ".json")
            if destination.exists() and json.loads(destination.read_text()) != config:
                raise ValueError(f"Existing profile differs: {destination.name}")
            if not destination.exists():
                study.dump(destination, config)
    rows, summaries, timing = measure(out, selected, profile)
    study.write_csv(out / "postprocess_timing.csv", timing)
    public = out / "publication"
    public.mkdir()
    study.dump(public / "config.json", dict(calibration=profile, holdout=heldout,
                                            comparison_run=BASE_RUN))
    study.dump(public / "statistics.json", dict(cross=cross.tolist(), energy=energy.tolist(),
                                                fitted_on=train["scene_ids"], cached_val32=32,
                                                fixed_a_minus_fixed_d=compare_d12000(rows),
                                                bootstrap_seed=42, bootstrap_repetitions=10000))
    study.dump(public / "metadata.json", dict(
        run_id=out.name, date=datetime.now(ZoneInfo("Asia/Hong_Kong")).date().isoformat(),
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=study.ROOT, text=True).strip(),
        dataset_version=study.CONFIG["dataset_version"], split_hash=study.CONFIG["split_hash"],
        evaluation_protocol="four-zone-development-v1", mic_counts=[8],
        algorithms={study.MODEL: {}}, model=profile["binding"]["model"],
        checkpoint=dict(id=profile["checkpoint_id"], sha256=sha), seed=None,
        environment=dict(device="cpu", torch=str(torch.__version__), numpy=np.__version__),
        training_steps=None, splits=dict(train_calibration=16, val=32, val_holdout=128),
        status="completed", development_validation=True))
    study.write_csv(public / "per_scene_metrics.csv", rows)
    study.write_csv(public / "summary.csv", [row for row in summaries if row["zone"] == "all"])
    study.write_csv(public / "per_zone_metrics.csv", [row for row in summaries if row["zone"] != "all"])
    seal_run(public)
    if args.publish:
        export_run(public, study.ROOT / "experiments", "neural", "research",
                   experiment_id=study.ARCHIVE.name.removesuffix("_research"), allow_comparison=True)


if __name__ == "__main__":
    main()
