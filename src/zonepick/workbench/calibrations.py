"""CPU fitting and inventory of immutable output processing profiles."""
import json

import h5py

from zonepick.calibration import ALGORITHM, BINDINGS, fit_zone_gains, profile_id, profiles
from zonepick.datasets.generate import dump
from zonepick.evaluation.incremental import condition, file_sha
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.car_geometry import geometry_for_scene
from zonepick.workbench.jobs import local_child, lock


def catalog(jobs):
    return [dict(id=profile_id(profile), profile=profile, frozen=True)
            for profile in profiles(jobs.project, jobs.root)]


def fit(jobs, request, path):
    import torch
    from zonepick.training.train import load_model

    start, count = request.get("start", 0), request.get("count", 16)
    if type(start) is not int or start < 0 or type(count) is not int or not 1 <= count <= 128:
        raise ValueError("请选择 1–128 个连续训练场景")
    if request.get("split", "train") != "train":
        raise ValueError("固定增益仅可使用训练集拟合")
    picked = request["checkpoint"]
    jobs.ensure_checkpoint_active(picked)
    checkpoint = jobs.checkpoint(picked)
    sha = file_sha(checkpoint)
    if request["sha256"] != sha:
        raise ValueError("检查点摘要已变化")
    torch.set_num_threads(1)
    model, state = load_model(checkpoint, expected_sha256=sha, raw=True)
    dataset, info = jobs.dataset(state["compatibility"]["dataset_version"])
    config = info["config"]
    if state["compatibility"]["split_hash"] != config["split_hash"] or start + count > config["counts"]["train"]:
        raise ValueError("训练划分身份或场景范围不匹配")
    model_config = state["model_config"]
    mic = model_config["mic_count"]
    identity, tasks, version = condition(jobs.project, dataset, config, "train", start, count, mic, model_config)
    identity.update(weight_sha256=sha, neural_version=version, model=model_config)

    def examples():
        processed = 0
        for shard, indices in tasks.items():
            with h5py.File(shard, "r") as store:
                for index, scene in indices:
                    geometry = geometry_for_scene(json.loads(store["metadata"][index]))
                    mixture = geometry.layout(mic).select(store["mixture"][index])
                    with torch.inference_mode():
                        output = model(torch.from_numpy(mixture[None]))[0].numpy()
                    yield output, store["reference"][index]
                    processed += 1
                    dump(path / "progress.json", dict(done=processed, total=count, scene=scene))
            if file_sha(shard) != identity["shard_sha256"][indices[0][1]]:
                raise ValueError("训练分片在拟合期间变化")

    gains, cross, energy = fit_zone_gains(examples())
    profile = dict(algorithm=ALGORITHM, checkpoint_id=picked,
                   binding={key: identity[key] for key in BINDINGS},
                   zone_order=list(ZONE_ORDER), train_scene_ids=identity["scene_ids"],
                   train_shard_sha256=identity["shard_sha256"], gains=gains.tolist())
    directory = jobs.root / ".calibration"
    if directory.resolve() != directory.absolute():
        raise ValueError("校准配置目录不可使用符号链接")
    identifier = profile_id(profile)
    with lock(jobs.root / ".jobs.lock"):
        jobs.ensure_checkpoint_active(picked)
        if file_sha(checkpoint) != sha:
            raise ValueError("检查点在拟合期间变化")
        directory.mkdir(exist_ok=True)
        target = local_child(directory, identifier + ".json")
        if not target.exists():
            dump(target, profile)
    return dict(id=identifier, profile=profile, cross=cross.tolist(), energy=energy.tolist())
