"""读取本地实验产物，按用户请求生成试听样本。"""

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version

import h5py
import numpy as np
import soundfile as sf

from zonepick.algorithms import get_algorithm
from zonepick.evaluation import si_sdr
from zonepick.evaluation.benchmark import classical_estimates
from zonepick.experiments import read_archive
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.car_geometry import geometry_for_scene, load_car_geometry


SPLITS = ("train", "val", "test")
CLASSICAL = ("identity", "das", "mvdr")
NEURAL = ("neural_baseline_v0", "spatialnet_small")
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
AUDIO_GAIN = 0.25


def child(root, *parts):
    if not all(SAFE.fullmatch(part) for part in parts):
        raise FileNotFoundError("无效资源标识")
    base = root.resolve()
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(base):
        raise FileNotFoundError("资源不存在")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Workbench:
    def __init__(self, project, runs, dataset_paths, *, archive=None, scenes=None, managed_runs=None):
        self.project = project
        self.archive = archive or project / "experiments"
        self.scenes = scenes or project / "data/scenes"
        self.runs = runs
        self.cache = runs / "web-v2-preview"
        self.dataset_paths = dataset_paths
        from zonepick.workbench.jobs import Jobs
        from zonepick.workbench.results import Results
        self.jobs = Jobs(project, managed_runs or runs, scenes=self.scenes, archive=self.archive)
        self.results = Results(self)

    def training_status(self):
        from zonepick.training.progress import process_started

        current = []
        for path in self.runs.glob("*/progress.json"):
            try:
                if path.is_symlink() or not path.resolve().is_relative_to(self.runs.resolve()):
                    continue
                data = read_json(path)
                if (data["status"] == "running" and data["process_started"] is not None
                        and process_started(data["pid"]) == data["process_started"]):
                    current.append({key: value for key, value in data.items()
                                    if key not in {"pid", "process_started"}})
            except (OSError, KeyError, ValueError):
                continue
        return max(current, key=lambda item: item["updated"], default=None)

    def system(self, *, checkpoints=True):
        payload = dict(status(self.project), training=self.training_status())
        if checkpoints:
            payload["checkpoints"] = self.checkpoints()
        return payload

    def datasets(self, *, details=False):
        items = []
        for directory in sorted(self.scenes.iterdir()) if self.scenes.is_dir() else []:
            file = directory / "dataset_info.json"
            if file.is_file() and directory.resolve().is_relative_to(self.scenes.resolve()):
                info = read_json(file)
                if details:
                    info["inventory"] = self.dataset_inventory(directory, info)
                items.append(dict(id=directory.name, **info))
        resources = [{"id": key, "available": bool(path and path.is_dir())}
                     for key, path in self.dataset_paths().items()]
        plan = read_json(self.project / "configs/benchmark/benchmark_v1.json")
        development_plans = {}
        for name in ("smoke_v2", "pilot_v2", "small_v2"):
            path = self.project / "configs/benchmark" / f"{name}.json"
            if path.is_file():
                development_plans[name] = sum(read_json(path)["counts"])
        result = dict(versions=items, resources=resources, plan=plan, development_plans=development_plans)
        if details:
            from zonepick.workbench.groups import Groups

            owners = {row["experiment_id"]: row for row in self.jobs.research().entries()}
            references = {}

            def register(dataset, owner, group=None):
                if dataset:
                    rows = references.setdefault(dataset, {})
                    entry = rows.setdefault(owner["experiment_id"], dict(id=owner["experiment_id"],
                                            number=owner["number"], title=owner["title"], groups=[]))
                    if group is not None:
                        entry["groups"].append(group)

            for owner in owners.values():
                for dataset in {owner.get("dataset_version"), owner.get("plan", {}).get("dataset")}:
                    register(dataset, owner)
            for group in Groups(self.jobs).records().values():
                owner = owners.get(group["experiment_id"])
                if owner and not group["archived"]:
                    register(group["config"]["dataset"], owner, group["name"])
            result["references"] = {key: list(rows.values()) for key, rows in references.items()}
        return result

    @staticmethod
    def dataset_inventory(directory, info):
        import h5py

        from zonepick.simulation.car_geometry import LAYOUT_SIZES, MIC_IDS
        from zonepick.workbench.training_checks import inspect_manifest

        config = info["config"]
        size = config.get("shard_size")
        splits = {}
        channels = set()
        for split, planned in config["counts"].items():
            files = sorted(path for path in (directory / split).glob("*.h5") if path.is_file())
            expected = {f"{index:06d}.h5" for index in range(0, planned, size)} if size else None
            splits[split] = dict(shards=len(files), complete={path.name for path in files} == expected if expected is not None else None)
            for path in files[:1]:
                try:
                    with h5py.File(path, "r") as shard:
                        channels.add(shard["mixture"].shape[-2])
                except (OSError, KeyError, IndexError):
                    channels.add(None)
        try:
            manifest = inspect_manifest(directory / "split_manifest.json")
            manifest = manifest | {"matches": manifest["sha256"] == config.get("split_hash")}
        except FileNotFoundError:
            manifest = None
        except (OSError, ValueError, TypeError):
            manifest = {"matches": False, "corpora": []}
        master = next(iter(channels)) if len(channels) == 1 else None
        return dict(manifest=manifest, splits=splits, master_channels=master,
                    layouts=LAYOUT_SIZES if master == len(MIC_IDS) else ())

    def _scene(self, dataset, split, scene):
        if split not in SPLITS or not re.fullmatch(rf"{split}-[0-9]{{6,}}", scene):
            raise ValueError("场景 ID 与划分不匹配")
        root = child(self.scenes, dataset)
        manifest = child(root, "dataset_info.json")
        if not manifest.is_file():
            raise FileNotFoundError("数据集版本不存在")
        config = read_json(manifest)["config"]
        number = int(scene.split("-")[-1])
        if number >= config["counts"][split]:
            raise FileNotFoundError("场景不存在")
        size = config["shard_size"]
        file = child(root, split, f"{number // size * size:06d}.h5")
        if not file.is_file():
            raise FileNotFoundError("场景分片不存在")
        return config, file, number % size

    def checkpoints(self, dataset=None, mic=None, algorithm=None, *, include_id=None, library=False, include_invalidated=False):
        from zonepick.workbench.model_library import snapshot_role

        root = self.project / "checkpoints"
        output = {}
        entries = read_archive(self.archive) if (self.archive / "INDEX.csv").is_file() else []
        for exp in entries:
            if not exp["category"].startswith("neural") or exp["status"] == "invalidated":
                continue
            for run in read_archive(self.archive, exp["experiment_id"])["runs"]:
                meta = run["metadata"]
                invalidation = self.jobs.invalidation(meta["run_id"])
                if invalidation and not include_invalidated:
                    continue
                stats = run.get("statistics.json") or {}
                model = meta.get("model", {}).get("name", "neural_baseline_v0")
                if ((algorithm and model != algorithm) or meta.get("training_steps") == 0
                        or (dataset and meta["dataset_version"] != dataset)
                        or (mic is not None and meta["mic_counts"] != [mic])):
                    continue
                latest = dict(id=stats.get("latest_checkpoint_id"), sha256=stats.get("latest_checkpoint_sha256"))
                checks = [(meta.get("checkpoint"), "best"), (latest, "latest")]
                checks.extend((check, snapshot_role(check["id"]))
                              for check in stats.get("checkpoint_snapshots", []))
                config_path = child(self.archive, *Path(exp["result_path"]).parts, "repetitions", meta["run_id"], "config.json")
                train = read_json(config_path).get("train", {}) if config_path.is_file() else {}
                for check, role in checks:
                    if not check or not check["id"] or not check["sha256"]:
                        continue
                    if exp["visibility"] == "development" and check["id"] != include_id:
                        continue
                    directory, separator, filename = check["id"].partition(".")
                    if not separator:
                        continue
                    path = child(root, directory, filename)
                    key = (exp["experiment_id"], meta["run_id"], check["id"], role) if library else check["id"]
                    if key in output:
                        continue
                    output[key] = dict(check, exists=path.is_file(), run_id=meta["run_id"],
                                               model_config=meta.get("model", {}), parameters=stats.get("parameters"),
                                               epoch=check.get("epoch"),
                                               status="archived", invalidation=invalidation,
                                               is_evaluation_reference=meta["evaluation_protocol"] != "neural-training-validation-v1",
                                               model=model, dataset=meta["dataset_version"], mic_count=meta["mic_counts"][0],
                                               experiment_id=exp["experiment_id"], group_id=stats.get("group_id"),
                                               l1_weight=train.get("l1_weight", 0.1) if model == "spatialnet_small" else None,
                                               bytes=path.stat().st_size if path.is_file() else None,
                                               configuration=train, pretrained_source=stats.get("pretrained_source"),
                                               training_calibration=train.get("training_calibration"),
                                               step=stats.get("best_checkpoint_step", meta.get("training_steps")) if role == "best"
                                               else check.get("step", meta.get("training_steps")), date=meta["date"], role=role)
        for job in self.jobs.list():
            cfg = job["config"]
            result = job.get("result") or {}
            invalidation = job.get("invalidation")
            if (invalidation and not include_invalidated or job["kind"] != "train" or job["status"] not in ("pending", "archived", "publication_failed")
                    or dataset and cfg["dataset"] != dataset or mic and cfg["mic_count"] != mic
                    or algorithm and cfg["model_name"] != algorithm):
                continue
            snapshots = {item["id"]: item for item in result.get("checkpoint_snapshots", [])}
            checks = []
            for role in ("latest", "best"):
                identifier = result.get(f"{role}_checkpoint_id")
                sha = result.get(f"{role}_checkpoint_sha256") or snapshots.get(identifier, {}).get("sha256")
                step = result.get("best_checkpoint_step", result.get("end_step")) if role == "best" else result.get("end_step")
                checks.append((identifier, sha, step, role))
            checks.extend((item["id"], item["sha256"], item.get("step"),
                           snapshot_role(item["id"]))
                          for item in snapshots.values())
            for identifier, sha, step, role in checks:
                if not identifier or not sha:
                    continue
                owner = job.get("experiment_id")
                key = (owner, job["run_id"], identifier, role) if library else identifier
                if key in output:
                    continue
                directory, _, filename = identifier.partition(".")
                path = child(root, directory, filename)
                exists = path.is_file()
                if not exists and not library:
                    continue
                output[key] = dict(id=identifier, sha256=sha, model=cfg["model_name"],
                                   dataset=cfg["dataset"], mic_count=cfg["mic_count"],
                                   experiment_id=owner, group_id=job.get("group_id"),
                                   l1_weight=cfg.get("l1_weight", 0.1) if cfg["model_name"] == "spatialnet_small" else None,
                                   bytes=path.stat().st_size if exists else None, configuration=cfg,
                                   model_config=cfg.get("spatial_parameters") or {"width": cfg.get("width", 16)},
                                   parameters=result.get("parameters"), pretrained_source=result.get("pretrained_source"),
                                   exists=exists, run_id=job["run_id"], step=step,
                                   date=job["date"], status=job["status"], role=role, invalidation=invalidation)
        return list(output.values())

    def models(self, *, include_invalidated=False):
        from zonepick.experiments.evaluations import EvaluationArchive
        from zonepick.workbench.groups import Groups

        from zonepick.workbench.model_library import assessment, checked_sha
        from zonepick.workbench.inference_variants import Variants, semantic
        from zonepick.workbench.series import training_series

        rows = self.checkpoints(library=True, include_invalidated=include_invalidated)
        stages = {(stage["experiment_id"], stage["run_id"]): (series, stage)
                  for series in training_series(self.jobs, history=False, include_invalidated=True) for stage in series["stages"]}
        training_weights = {(row["experiment_id"], row["id"], row["sha256"]) for row in rows
                            if (row["experiment_id"], row["run_id"]) in stages and not row["invalidation"]}
        rows = [row for row in rows if not row.get("is_evaluation_reference")
                or (row["experiment_id"], row["id"], row["sha256"]) not in training_weights]
        owners = {entry["experiment_id"]: entry for entry in self.jobs.research().entries()}
        groups = Groups(self.jobs).records()
        references = self.results.reference_details()
        evaluations = {}
        for owner in {row["experiment_id"] for row in rows if row["experiment_id"]}:
            try:
                archive = EvaluationArchive(self.archive, owner)
            except FileNotFoundError:
                continue
            metadata = self.evaluation_metadata(owner)
            for record in archive.all_latest():
                if metadata.get(record["evaluation_id"], {}).get("state", "active") != "active":
                    continue
                if (summary := assessment(archive, record)) is not None:
                    key = (owner, record["identity"]["weight_sha256"])
                    evaluations.setdefault(key, []).append(summary)
        variants = Variants(self.jobs)
        registered = {owner: variants.list(owner) for owner in owners}
        pinned = self.results.model_pins()
        managed = {job["run_id"]: job for job in self.jobs.list()}
        for row in rows:
            directory, _, filename = row["id"].partition(".")
            path = child(self.project / "checkpoints", directory, filename)
            sha = checked_sha(path) if row["exists"] else None
            series, stage = stages.get((row["experiment_id"], row["run_id"]), ({}, {}))
            row.update(
                can_invalidate=managed.get(row["run_id"], {}).get("status") in ("archived", "pending", "failed", "publication_failed"),
                experiment_number=owners.get(row["experiment_id"], {}).get("number"),
                experiment_title=owners.get(row["experiment_id"], {}).get("title"),
                group_name=groups.get(row["group_id"], {}).get("name"),
                series_id=series.get("id", row["run_id"]), series_number=series.get("number"),
                series_step=series.get("step"), series_date=series.get("stages", [stage])[-1].get("date", row["date"]),
                series_epoch=series.get("epoch"),
                series_status=series.get("stages", [stage])[-1].get("status", row.get("status")),
                local_path=f"checkpoints/{directory}/{filename}",
                verified_sha256=sha if sha == row["sha256"] else None,
                integrity_error=bool(row["exists"] and sha != row["sha256"]),
                pinned=pinned.get(row["id"]) == row["sha256"],
                references=sorted(references.get(row["id"], [])),
                evaluations=evaluations.get((row["experiment_id"], row["sha256"]), []),
                inference_variants=[variant for variant in registered.get(row["experiment_id"], [])
                                    if variant["source"]["checkpoint"] == row["id"]
                                    and variant["source"]["sha256"] == row["sha256"]],
            )
            embedded = row.get("training_calibration")
            for evaluation in row["evaluations"]:
                evaluation["model_output"] = semantic(evaluation["processing"], embedded) == "complete"
        return rows

    def model_comparison(self, data):
        from zonepick.workbench.model_library import paired_comparison

        return paired_comparison(self, data)

    @lru_cache(maxsize=4)
    def _inference_revision(self):
        from inspect import getsource

        digest = hashlib.sha256()
        source = Path(__file__).resolve().parents[1]
        files = [source / name for name in ("calibration.py", "simulation/car_geometry.py", "regions/car_zones.py")]
        for group in ("algorithms", "training", "evaluation"):
            files.extend(sorted((source / group).rglob("*.py")))
        for path in files:
            digest.update(path.read_bytes())
        # Scene selection and output resolution enter the cache key through the
        # concrete scene, checkpoint and processing parameters below.
        digest.update(getsource(type(self)._scene_result).encode())
        signature = digest.hexdigest()
        # B18 changes how the same processing plan is selected. Retain the v3
        # cache key when the audited renderer and numerical sources match.
        if signature == "0749afe8a607963b1b5f62195ad83c18e7c5d91a3cf457bfad9a0495a4dd8af8":
            return "7e3fa44b2c819062077cd4297e1409311fd6749af75bbc906082aac9b655fda2"
        # Workbench 2.0 changes scene inspection after the cached prediction
        # is read. The renderer, processing plan and numerical files are unchanged.
        # The cumulative training budget changes no prediction code.
        if signature in {
            "f6ab44499ca56e41eb65d95f1868e60776ddc5394c6bc8172bd9ad16115f9948",
            "ae6f0c8b2f429d515bb2d7bdda896329be14b5d5d771023de5130ed9a7ae5515",
        }:
            return "8647add724f356e463d6616e3f099229279fdf3a563c0613ca1920aa78b53251"
        return signature

    def _estimate_path(self, config, scene, mic, algorithm, checkpoint, shard, processing=None):
        parameters = get_algorithm(algorithm).parameters() if algorithm in CLASSICAL else {}
        key = json.dumps([3, config, scene, mic, algorithm, parameters, (checkpoint or {}).get("sha256"),
                          self._inference_revision(), shard.stat().st_mtime_ns, processing], sort_keys=True)
        from zonepick.workbench.jobs import local_child
        return local_child(self.cache.absolute(), hashlib.sha256(key.encode()).hexdigest() + ".npy")

    def _scene_processing(self, config, chosen, layout, output_mode, calibration_id):
        if not chosen:
            return {}
        from zonepick.calibration import resolve_output
        from zonepick.evaluation.incremental import source_versions
        from zonepick.training.train import read_checkpoint

        directory, _, filename = chosen["id"].partition(".")
        path = child(self.project / "checkpoints", directory, filename)
        state = read_checkpoint(path, chosen["sha256"])
        model = state["model_config"]
        identity = dict(dataset=config["dataset_version"], split_hash=config["split_hash"],
                        weight_sha256=chosen["sha256"], model=model, mic_count=model["mic_count"],
                        neural_version=source_versions(self.project, model)["neural"],
                        channel_ids=list(layout.channel_ids), sample_rate=config["sample_rate"],
                        reference=config["evaluation_protocol"])
        variant = None
        if output_mode and output_mode.startswith("V-"):
            from zonepick.workbench.inference_variants import Variants

            variant = Variants(self.jobs).read(output_mode)
            binding = variant["source"]
            if (binding["checkpoint"] != chosen["id"] or binding["sha256"] != chosen["sha256"]
                    or calibration_id is not None):
                raise ValueError("试听方案与所选检查点不一致")
            output_mode, calibration_id = variant["output_mode"], variant["calibration_id"]
        resolved = resolve_output(self.project, identity, state, output_mode or "deployment", calibration_id,
                                  local=self.jobs.root)
        if variant and variant["processing"] != resolved:
            raise ValueError("登记方案的实际参数已变化")
        if "postprocess" in resolved:
            return dict(algorithm=resolved["postprocess"]["algorithm"], profile=resolved["postprocess"])
        return resolved.get("output_processing", {})

    def scene(self, *args, **options):
        from zonepick.workbench.results import cache_lock
        with cache_lock(self.runs.absolute()):
            return self._scene_result(*args, **options)

    def _scene_result(self, dataset, split, scene, mic, algorithm, checkpoint="", expected_sha256=None, output_mode="deployment", calibration_id=None, *, render=False):
        if algorithm not in (*CLASSICAL, *NEURAL):
            raise ValueError("算法不可用")
        config, file, row = self._scene(dataset, split, scene)
        checks = self.checkpoints(dataset, mic, algorithm, include_id=checkpoint) if algorithm in NEURAL else []
        chosen = next((check for check in checks if check["id"] == checkpoint and check["exists"]), None)
        if checkpoint and not chosen:
            raise ValueError("检查点与数据集或 MIC 布局不匹配")
        if expected_sha256 is not None and (not chosen or chosen["sha256"] != expected_sha256):
            raise ValueError("所选检查点 SHA-256 已变化")
        if render and chosen:
            from zonepick.evaluation.incremental import file_sha

            directory, _, filename = checkpoint.partition(".")
            model_path = child(self.project / "checkpoints", directory, filename)
            if file_sha(model_path) != chosen["sha256"]:
                raise ValueError("检查点 SHA-256 不匹配")
        with h5py.File(file, "r") as store:
            metadata = json.loads(store["metadata"][row])
            mixture = store["mixture"][row]
            reference = store["reference"][row]
            activity = store["activity"][row].tolist() if "activity" in store else None
        geometry = geometry_for_scene(metadata)
        layout = geometry.layout(mic)
        selected = layout.select(mixture)
        processing = self._scene_processing(config, chosen, layout, output_mode, calibration_id)
        raw_cache = self._estimate_path(config, scene, mic, algorithm, chosen, file)
        cache = self._estimate_path(config, scene, mic, algorithm, chosen, file, processing or None)
        rate = config["sample_rate"]
        if render and not cache.is_file():
            if algorithm in NEURAL:
                if not chosen:
                    raise ValueError("请选择可用的检查点")
                import torch
                from zonepick.training.train import load_model

                from zonepick.calibration import process_output
                from zonepick.evaluation.benchmark import _read_prediction, _write_prediction

                estimates = _read_prediction(raw_cache, reference.shape)
                if estimates is None:
                    model, state = load_model(model_path, expected_sha256=chosen["sha256"], raw=True)
                    if state["model_config"].get("name", "neural_baseline_v0") != algorithm:
                        raise ValueError("检查点与模型不匹配")
                    if state["compatibility"]["split_hash"] != config["split_hash"]:
                        raise ValueError("检查点对应不同的数据划分")
                    with torch.inference_mode():
                        estimates = model(torch.from_numpy(selected[None]))[0].numpy()
                    if processing and estimates.shape == reference.shape and np.isfinite(estimates).all():
                        _write_prediction(raw_cache, estimates, preserve=True)
                estimates = process_output(estimates, processing, selected[layout.channel_ids.index("M0")]
                                           if "M0" in layout.channel_ids else None)
            else:
                estimates = classical_estimates(get_algorithm(algorithm), selected, geometry, layout, rate)
            if estimates.shape != reference.shape or not np.isfinite(estimates).all():
                raise ValueError("输出维度或数值无效")
            self.cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.cache) as staging:
                staged = Path(staging) / cache.name
                np.save(staged, estimates)
                staged.replace(cache)
        estimate = np.load(cache, allow_pickle=False) if cache.is_file() else None
        baseline = classical_estimates(get_algorithm("identity"), selected, geometry, layout, rate) if estimate is not None else None
        from zonepick.evaluation.metrics import AMPLITUDE_PROTOCOL, amplitude_diagnostics

        coupling = None
        if estimate is not None:
            # Same joint projection and row order as the frozen benchmark.
            centered = reference.astype("float64")
            centered -= centered.mean(axis=1, keepdims=True)
            inv = np.linalg.pinv(centered @ centered.T, rcond=1e-8)
            coupling = [((inv @ (centered @ (signal - signal.mean()))) ** 2).tolist()
                        for signal in estimate]
        zones = []
        for index, zone in enumerate(ZONE_ORDER):
            active = bool(np.any(reference[index]))
            score = si_sdr(estimate[index], reference[index]) if active and estimate is not None else None
            base = si_sdr(baseline[index], reference[index]) if score is not None else None
            zones.append(dict(id=zone, active=active, si_sdr_db=score,
                              occupied=zone in metadata.get("occupied", [source.get("zone") for source in metadata["sources"]]),
                              activity=activity[index] if activity is not None else None,
                              si_sdri_db=score - base if base is not None else None,
                              amplitude_protocol=AMPLITUDE_PROTOCOL if estimate is not None else None,
                              amplitude=amplitude_diagnostics(estimate[index], reference[index], active=active)
                              if estimate is not None else None,
                              residual_power=float(np.mean(estimate[index] ** 2)) if not active and estimate is not None else None))
        # 旧版分片未记录逐场景位置，按原生成器的集合偏移重建坐标。
        positions = []
        for source in metadata["sources"]:
            zone = source.get("zone")
            position = source.get("position")
            if (position is None and zone in ZONE_ORDER
                    and config["dataset_version"] in ("pilot_v1", "smoke_v1")):
                x, y, z = geometry.seats[ZONE_ORDER.index(zone)]
                position = [x, y + {"train": -.06, "val": 0, "test": .06}[split], z]
            positions.append(dict(zone=zone, position=position,
                                  active_intervals=source.get("activity_intervals", source.get("active_intervals"))))
        return dict(config=config, scene_id=metadata["scene_id"], language=metadata["language"],
                    snr_db=metadata.get("snr_db"), noise=metadata.get("noise_id"),
                    rir=metadata.get("rir"), overlap=metadata.get("overlap"), sir=metadata.get("sir_db"),
                    speakers=positions, zones=zones, coupling=coupling, geometry=geometry.to_dict(),
                    channels=layout.channel_ids, reference_channel=layout.channel_ids[layout.reference_channel],
                    estimate_available=estimate is not None, checkpoints=checks, audio_gain=AUDIO_GAIN,
                    output_mode=output_mode, output_processing=processing)

    def audio(self, *args, **kwargs):
        from zonepick.workbench.results import cache_lock
        with cache_lock(self.runs.absolute()):
            return self._audio_result(*args, **kwargs)

    def _audio_result(self, dataset, split, scene, mic, algorithm, checkpoint, kind, channel, *, encoding="pcm16", output_mode="deployment", calibration_id=None):
        config, file, row = self._scene(dataset, split, scene)
        layout = load_car_geometry().layout(mic)
        with h5py.File(file, "r") as store:
            if kind == "mixture" and channel in layout.channel_ids:
                signal = store["mixture"][row, int(channel[1:])]
            elif kind == "reference" and channel in ZONE_ORDER:
                signal = store["reference"][row, ZONE_ORDER.index(channel)]
            elif kind == "estimate" and channel in ZONE_ORDER:
                chosen = next((c for c in self.checkpoints(dataset, mic, algorithm, include_id=checkpoint) if c["id"] == checkpoint and c["exists"]), None) if checkpoint else None
                if algorithm not in (*CLASSICAL, *NEURAL) or (checkpoint and not chosen):
                    raise FileNotFoundError("输出不存在")
                geometry = geometry_for_scene(json.loads(store["metadata"][row]))
                processing = self._scene_processing(config, chosen, geometry.layout(mic), output_mode, calibration_id)
                path = self._estimate_path(config, scene, mic, algorithm, chosen, file, processing or None)
                if not path.is_file():
                    raise FileNotFoundError("算法输出尚未生成")
                signal = np.load(path, allow_pickle=False)[ZONE_ORDER.index(channel)]
            else:
                raise FileNotFoundError("试听通道不存在")
        output = io.BytesIO()
        if encoding == "float32":
            sf.write(output, signal, config["sample_rate"], format="WAV", subtype="FLOAT")
        elif encoding == "pcm16":
            sf.write(output, signal * AUDIO_GAIN, config["sample_rate"], format="WAV", subtype="PCM_16")
        else:
            raise ValueError("未知试听编码")
        return output.getvalue()

    def diagnostic_audio(self, identifier, run_id, name):
        if name not in {"mixture", *ZONE_ORDER, *(f"{zone}-reference" for zone in ZONE_ORDER)}:
            raise FileNotFoundError("诊断试听信号不存在")
        experiment = read_archive(self.archive, identifier)
        run = next((item for item in experiment["runs"] if item["metadata"]["run_id"] == run_id), None)
        if (run is None or run["metadata"].get("training_steps") != 0
                or run["metadata"].get("model", {}).get("name") != "spatialnet_small"
                or (run.get("statistics.json") or {}).get("untrained") is not True):
            raise FileNotFoundError("没有对应的未训练诊断试听")
        path = child(self.runs, run_id, "untrained-diagnostic-audio", f"{name}.wav")
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise FileNotFoundError("本地诊断试听不存在")
        return path.read_bytes()

    def evaluation_metadata(self, experiment):
        from zonepick.workbench.jobs import local_child, read

        try:
            return read(local_child(self.jobs.root, f"evaluation-{experiment}.json"))
        except FileNotFoundError:
            return {}

    def edit_evaluation(self, data):
        from zonepick.experiments.evaluations import EvaluationArchive
        from zonepick.workbench.jobs import dump, local_child, lock

        experiment, identifier, action = (data[key] for key in ("id", "record", "action"))
        result = read_archive(self.archive, experiment)
        entry = self.jobs.research().get(experiment, include_deleted=True)
        if entry and entry.get("deleted_at"):
            raise ValueError("请先恢复所属实验")
        if not EvaluationArchive(self.archive, experiment).latest(identifier) and not any(
                run["metadata"]["run_id"] == identifier and
                run["metadata"]["evaluation_protocol"] != "neural-training-validation-v1"
                for run in result["runs"]):
            raise ValueError("评测记录不存在")
        path = local_child(self.jobs.root, f"evaluation-{experiment}.json")
        with lock(self.jobs.root / ".evaluation-metadata.lock"):
            records = self.evaluation_metadata(experiment)
            record = records.setdefault(identifier, {})
            if action == "rename":
                if not isinstance(data["name"], str):
                    raise ValueError("名称须为文本")
                name = data["name"].strip()
                if len(name) > 120:
                    raise ValueError("名称最多 120 个字符")
                record["name"] = name
            elif action == "archive" and record.get("state", "active") == "active":
                record["state"] = "archived"
            elif action == "trash" and record.get("state") != "trashed":
                record.update(previous_state=record.get("state", "active"), state="trashed")
            elif action == "restore":
                record["state"] = record.pop("previous_state", "active")
            else:
                raise ValueError("当前状态无法执行该操作")
            dump(path, records)
            return record

    def evaluations(self, experiment):
        from zonepick.datasets.generate import digest
        from zonepick.workbench.inference_variants import processing, semantic
        from zonepick.calibration import matching_profile
        from zonepick.evaluation.incremental import source_versions
        from zonepick.experiments.evaluations import EvaluationArchive
        from zonepick.workbench.evaluations import available_snapshots

        try:
            archive = EvaluationArchive(self.archive, experiment)
        except FileNotFoundError:
            if self.jobs.research().get(experiment) is None:
                raise
            return dict(snapshots=[], records=[], tasks=self.evaluation_tasks(experiment))
        metadata = self.evaluation_metadata(experiment)
        snapshots = available_snapshots(self.jobs, experiment)
        for snapshot in snapshots:
            reason = "此权重没有绑定到当前推理、数据和通道条件的配置"
            snapshot["calibrated_available"] = False
            try:
                _, dataset = self.jobs.dataset(snapshot["dataset"])
                config = dataset["config"]
                snapshot["counts"] = config["counts"]
                model = snapshot["model_config"]
                identity = dict(weight_sha256=snapshot["sha256"], model=model,
                                neural_version=source_versions(self.project, model)["neural"],
                                dataset=snapshot["dataset"], split_hash=config["split_hash"],
                                mic_count=snapshot["mic"], channel_ids=list(load_car_geometry().layout(snapshot["mic"]).channel_ids),
                                sample_rate=config["sample_rate"], reference=config["evaluation_protocol"])
                snapshot["calibrated_available"] = bool(snapshot["exists"] and matching_profile(
                    self.jobs.project, identity, local=self.jobs.root))
            except (OSError, ValueError, KeyError):
                snapshot["counts"] = {}
                reason = "本机数据或校准配置不可用"
            snapshot["calibration_reason"] = None if snapshot["calibrated_available"] else reason
        by_weight = {(row["stage"], row["sha256"]): row for row in snapshots}
        records = []
        for item in archive.all_latest():
            record = archive.describe(item)
            active = processing(item["identity"])
            snapshot = by_weight.get((item["identity"]["stage"], item["identity"]["weight_sha256"]))
            record["processing_id"] = digest(active)
            record["semantic"] = semantic(active, snapshot["training_calibration"]) if snapshot else None
            record["display"] = metadata.get(item["evaluation_id"], {})
            record["invalidation"] = self.jobs.invalidation(item["identity"]["stage"])
            record["revisions"] = [{name: revision[name] for name in ("revision", "run_id", "note", "provenance")}
                                   for revision in archive.revisions(item["evaluation_id"])]
            records.append(record)
        return dict(snapshots=snapshots, records=records, tasks=self.evaluation_tasks(experiment))

    def evaluation_tasks(self, experiment):
        tasks = []
        for job in self.jobs.list():
            if job["kind"] != "evaluate" or job.get("experiment_id") != experiment:
                continue
            task = {key: job.get(key) for key in ("run_id", "source_run", "evaluation_id", "status", "failure")}
            if job.get("classical"):
                task.update(classical=True, dataset=job["config"]["dataset"],
                            failure=job.get("failure") or job.get("archive_failure"))
            plan = job.get("evaluation")
            if plan:
                identity = plan["identity"]
                task.update({key: identity[key] for key in ("dataset", "split", "weight_sha256")})
                scenes = identity["scene_ids"]
                task.update(scene_range=[scenes[0], scenes[-1]], scenes_total=len(scenes),
                            role=plan.get("role") or plan["checkpoint_id"].rsplit(".", 2)[-2],
                            step=plan.get("step"))
                if job.get("progress"):
                    task["progress"] = {key: value for key, value in job["progress"].items()
                                        if key != "scene_ids"}
            tasks.append(task)
        return tasks

    def evaluation_rows(self, experiment, identifier, revision, algorithm, page, *,
                        zone="", scene_filter="", sort="", order="asc"):
        from zonepick.experiments.evaluations import EvaluationArchive, timing_status_for

        archive = EvaluationArchive(self.archive, experiment)
        records = archive.revisions(identifier)
        item = next((item for item in records if item["revision"] == revision), None) if revision else archive.latest(identifier)
        if not item or algorithm not in item["parts"] or page < 1:
            raise ValueError("无效的评测修订、算法或页码")
        rows = archive.rows(item, algorithm)
        part = item["parts"][algorithm]
        status = timing_status_for(part, rows)
        rows = filtered_evaluation_rows(rows, zone, scene_filter, sort, order)
        return dict(rows=rows[(page-1)*30:page*30], total=len(rows), timing=part["timing"],
                    timing_status=status)

    def scene_metrics(self, identifier, run, page, algorithm):
        import csv

        if page < 1:
            raise ValueError("页码必须为正整数")
        path = self.export(identifier, run, "per_scene_metrics.csv")
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = [row for row in reader if not algorithm or row.get("algorithm") == algorithm]
            columns = reader.fieldnames or []
        size = 30
        return {"rows": rows[(page - 1) * size:page * size], "total": len(rows), "page_size": size, "columns": columns}

    def experiment(self, identifier):
        research = self.jobs.research().get(identifier, include_deleted=True)
        try:
            result = read_archive(self.archive, identifier)
        except FileNotFoundError:
            if not research:
                raise
            return {"experiment": research, "description": "", "runs": []}
        if research:
            result["experiment"].update(research)
        root = self.archive / result["experiment"]["result_path"]
        result["description"] = (root / "README.md").read_text(encoding="utf-8")
        metadata = self.evaluation_metadata(identifier)
        for run in result["runs"]:
            run["display"] = metadata.get(run["metadata"]["run_id"], {})
            run["invalidation"] = self.jobs.invalidation(run["metadata"]["run_id"])
            directory = child(root, "repetitions", run["metadata"]["run_id"])
            run["config"] = read_json(directory / "config.json")
            review = directory / "stage_review.md"
            if review.is_file() and not review.is_symlink():
                run["stage_review"] = review.read_text(encoding="utf-8")
            run["files"] = [item.name for item in sorted(directory.iterdir())
                            if item.is_file() and item.suffix in {".csv", ".json"}]
            run["diagnostic_listening"] = (
                (run.get("statistics.json") or {}).get("untrained") is True
                and (self.runs / run["metadata"]["run_id"] / "untrained-diagnostic-audio" / "mixture.wav").is_file())
            from zonepick.workbench.jobs import local_child
            attachment_dir = local_child(self.jobs.root, f'artifacts-{run["metadata"]["run_id"]}')
            run["attachments"] = [path.name for path in sorted(attachment_dir.iterdir())
                                  if path.is_file() and not path.is_symlink()
                                  and self._attachment_name(path.name)] if attachment_dir.is_dir() else []
            run["figures"] = [item.name for item in sorted((directory / "figures").glob("*"))
                              if item.suffix in {".png", ".svg"}]
            history = directory / "training_history.csv"
            if history.is_file():
                import csv
                with history.open(encoding="utf-8") as stream:
                    run["history"] = list(csv.DictReader(stream))
        return result

    @staticmethod
    def _attachment_name(name):
        return (name in ("console.log", "per_scene_metrics.csv", "audio.json") or
                re.fullmatch(r"(mixture-M[0-9]|(?:estimate|reference)-(?:FL|FR|RL|RR))\.wav", name) or
                re.fullmatch(r"[a-zA-Z0-9_-]{1,96}\.(?:png|svg)", name))

    def attachment(self, experiment, run, name):
        from zonepick.workbench.jobs import local_child
        entries = read_archive(self.archive, experiment)["runs"]
        if not self._attachment_name(name) or not any(entry["metadata"]["run_id"] == run for entry in entries):
            raise FileNotFoundError("归档附件不存在")
        return local_child(local_child(self.jobs.root, f"artifacts-{run}"), name)

    def export(self, identifier, run, name):
        entry = next((entry for entry in read_archive(self.archive) if entry["experiment_id"] == identifier), None)
        if entry is None:
            raise FileNotFoundError("实验不存在")
        root = self.archive / entry["result_path"]
        extension = Path(name).suffix
        if extension in {".png", ".svg"}:
            path = child(root, "repetitions", run, "figures", name)
        elif extension in {".csv", ".json"}:
            path = child(root, "repetitions", run, name)
        else:
            raise FileNotFoundError("文件类型不支持")
        if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            raise FileNotFoundError("文件不可用")
        return path


@lru_cache(maxsize=4)
def system_status(project, time_slot):
    def command(*args):
        try:
            return subprocess.check_output(args, cwd=project, text=True, timeout=3,
                                           stderr=subprocess.DEVNULL).strip()
        except (subprocess.SubprocessError, OSError):
            return ""

    from zonepick.workbench.devices import inventory

    devices = inventory(Path(project))
    packages = {}
    for name in ("torch", "pyroomacoustics", "tensorboard", "h5py"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cuda = re.search(r"\+cu(\d{2})(\d)$", packages.get("torch") or "")
    packages["CUDA (PyTorch build)"] = ".".join(cuda.groups()) if cuda else None
    memory = Path("/proc/meminfo")
    cpu = Path("/proc/cpuinfo")
    model = next((line.split(":", 1)[1].strip() for line in cpu.read_text().splitlines()
                  if line.startswith("model name")), platform.machine()) if cpu.is_file() else platform.machine()
    ram = {key: int(value.split()[0]) * 1024 for key, value in
           (line.split(":", 1) for line in memory.read_text().splitlines())
           if key in {"MemTotal", "MemAvailable"}} if memory.is_file() else {}
    return dict(git=command("git", "rev-parse", "--short", "HEAD"),
                branch=command("git", "branch", "--show-current"),
                upstream=command("git", "rev-parse", "--short", "@{upstream}"),
                python=platform.python_version(), packages=packages, gpu=devices,
                cpu=model, memory=ram, disk=shutil.disk_usage(project)._asdict())


def status(project):
    return system_status(project, int(time.monotonic() // 10))


def filtered_evaluation_rows(rows, zone, scene_filter, sort, order):
    """Sort valid numbers before pagination. Missing values always come last."""
    if zone and zone not in ZONE_ORDER or order not in ("asc", "desc"):
        raise ValueError("未知座区或排序方向")
    selected = [r for r in rows if (not zone or r.get("zone") == zone)
                and scene_filter in r["scene_id"]]
    if not sort:
        return selected
    valid, missing = [], []
    for row in selected:
        value = row.get(sort)
        if isinstance(value, (int, float)) and np.isfinite(value):
            valid.append(row)
        else:
            missing.append(row)
    return sorted(valid, key=lambda r: r[sort], reverse=order == "desc") + missing
