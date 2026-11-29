"""Produce reproducible, CPU-only V2 quality, acoustics and model evidence."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
from uuid import uuid4

import h5py
import numpy as np
import soundfile as sf

from zonepick.algorithms import get_algorithm
from zonepick.datasets.development_v2 import PROTOCOL, _convolve, mix_sources, sample_geometry
from zonepick.datasets.generate import create_run
from zonepick.evaluation import si_sdr
from zonepick.evaluation.benchmark import classical_estimates
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.cabin_rir import RIRConfig, cabin_rir
from zonepick.simulation.car_geometry import load_car_geometry


def config_for(dataset):
    return json.loads((dataset / "dataset_info.json").read_text())


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def quality(dataset):
    info = config_for(dataset)
    rows = []
    stats = dict(info["quality"])
    corpora = Counter()
    overlaps = []
    for split in ("train", "val", "test"):
        for shard_index, path in enumerate(sorted((dataset / split).glob("*.h5"))):
            with h5py.File(path) as shard:
                for i, data in enumerate(shard["metadata"]):
                    meta = json.loads(data)
                    corpora.update(noise["corpus"] for noise in meta["noise"])
                    overlaps.append(meta["overlap"])
                    if shard_index < 3 and i % 4 == 0:
                        for source in meta["sources"]:
                            x, y, z = source["position"]
                            rows.append(dict(split=split, scene_id=meta["scene_id"], zone=source["zone"],
                                             x_m=x, y_m=y, z_m=z))
    assert len(overlaps) == stats["scenes"]
    assert abs(np.mean(overlaps)-stats["overlap_mean"]) < 1e-8
    stats["noise_source_corpora"] = dict(corpora)
    return create_run(dict(info["config"], code_commit=revision()), "quality", {},
                      statistics=stats, tables={"per_scene_metrics.csv": rows})


def acoustic_diagnostics(dataset):
    geometry = load_car_geometry()
    varied = sample_geometry(np.random.default_rng(42), PROTOCOL)
    positions = list(geometry.zones.representatives)
    source = np.random.default_rng(42).normal(0, .02, size=(5,16000)).astype("float32")
    stats = {}
    with tempfile.TemporaryDirectory() as directory:
        start = perf_counter()
        first = cabin_rir(varied, varied.zones.representatives, RIRConfig(), directory)
        stats["cache_cold_seconds"] = perf_counter() - start
        start = perf_counter()
        second = cabin_rir(varied, varied.zones.representatives, RIRConfig(), directory)
        stats["cache_warm_seconds"] = perf_counter() - start
        stats["cache_bytes"] = (Path(directory) / f"{first.cache_id}.npz").stat().st_size
        assert second.cache_hit and np.array_equal(first.responses, second.responses)
    center = geometry.zones.dividers[0]
    points = [(center - .3, 1., 1.), (center + .3, 1., 1.)]
    responses = cabin_rir(geometry, points, RIRConfig(backend="free_field")).responses
    stats["mirror_2mic_max_abs"] = float(np.max(np.abs(responses[0,[8,9]]-responses[1,[8,9]])))
    responses = cabin_rir(varied, points, RIRConfig(backend="free_field")).responses
    stats["jittered_2mic_max_abs"] = float(np.max(np.abs(responses[0,[8,9]]-responses[1,[8,9]])))
    rows = []
    cases = [("single_free", 1, "free_field", False), ("double_free", 2, "free_field", False),
             ("four_free", 4, "free_field", False), ("four_reverb", 4, "shoebox", False),
             ("four_noisy", 4, "shoebox", True), ("boundary", 2, "free_field", False),
             ("rear_center_unassigned", 5, "free_field", False),
             ("same_zone_multiple", 2, "free_field", False)]
    for name, size, backend, noisy in cases:
        points = positions[:size] if name != "boundary" else [(center - .005, 1., 1.), (center + .005, 1., 1.)]
        if name == "rear_center_unassigned":
            points = [*points, (center, 2.16, 1.12)]
        elif name == "same_zone_multiple":
            points = [positions[0], (.52, 1.20, 1.18)]
        points = [*points, (.38, .37, .95)] if noisy else points
        result = cabin_rir(geometry, points, RIRConfig(backend=backend))
        waves = [_convolve(data, rir) for data, rir in zip(source, result.responses)]
        assigned = min(size, 4)
        labels = [geometry.zones.zone_id(p) for p in points[:assigned]]
        noise = waves[-1] if noisy else np.zeros_like(waves[0])
        mix, target = mix_sources(waves[:assigned], labels, noise, interference=waves[assigned:size])
        if name == "rear_center_unassigned":
            assert np.array_equal(mix, target.sum(axis=0) + waves[4])
            stats["fifth_speaker_unassigned"] = True
        elif name == "same_zone_multiple":
            assert np.array_equal(target[0], waves[0] + waves[1]) and not target[1:].any()
            stats["same_zone_additivity"] = True
        layout = geometry.layout(8)
        selected = layout.select(mix)
        changes = []
        for algorithm in ("identity", "das", "mvdr", "oracle_known_noise"):
            if algorithm == "oracle_known_noise" and not noisy:
                continue
            if algorithm == "oracle_known_noise":
                out = classical_estimates(get_algorithm("das"), layout.select(mix-noise), geometry, layout, 16000)
            else:
                out = classical_estimates(get_algorithm(algorithm), selected, geometry, layout, 16000)
            scores = [si_sdr(wave, ref) for wave, ref in zip(out, target[:,0])]
            valid = [v for v in scores if v is not None]
            changes.append(dict(condition=name,algorithm=algorithm,mic_count=8,
                                si_sdr_db=float(np.mean(valid)) if valid else None,
                                scored_zones=len(valid)))
        rows.extend(changes)
    primary = [r for r in rows if r["algorithm"] != "oracle_known_noise"]
    stats["oracle_rows"] = [r for r in rows if r["algorithm"] == "oracle_known_noise"]
    stats["direct_path_fixture"] = "seed42-independent-broadband-v1"
    config = dict(config_for(dataset)["config"], code_commit=revision(),
                  evaluation_protocol="v2-controlled-acoustics-v1")
    return create_run(config, "acoustics", {}, statistics=stats, tables={"summary.csv": primary}, mic_counts=(8,2))


def spatialnet(dataset):
    import torch
    from zonepick.training.dataset import FourZoneDataset
    from zonepick.training.model import build_model
    from zonepick.training.spatialnet import ARCHITECTURE, UPSTREAM, fixed_zone_loss
    from zonepick.training.train import load_model

    torch.set_num_threads(1)
    torch.manual_seed(42)
    data = FourZoneDataset(dataset, "val", 8, samples=2048, include_activity=True)
    wave, reference, labels = data[0]
    wave, reference = (torch.from_numpy(x[None]) for x in (wave, reference))
    # A silent crop is informative for spatial loss but cannot verify active-target gradients.
    if not reference.any():
        raise ValueError("Diagnostic crop has no activity")
    spec = dict(name="spatialnet_small", mic_count=8)
    model = build_model(**spec)
    roundtrip = (model.synthesis(model.analysis(wave), wave.shape[-1])-wave).abs().max().item()
    started = perf_counter()
    estimate = model(wave)
    loss = fixed_zone_loss(estimate, reference)
    loss.backward()
    elapsed = perf_counter()-started
    gradients = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    directory = Path("checkpoints") / f"spatialnet-cpu-check-{uuid4().hex[:10]}"
    directory.mkdir(parents=True)
    path = directory / "untrained.pt"
    baseline = config_for(dataset)["config"]
    torch.save(dict(model_config=spec, model=model.state_dict(),
                    compatibility={key: baseline[key] for key in ("dataset_version", "split_hash")}), path)
    reloaded, _ = load_model(path)
    model.eval()
    with torch.inference_mode():
        output = reloaded(wave)
        reload_error = (output-model(wave)).abs().max().item()
    assert gradients and reload_error == 0 and roundtrip < 2e-6 and output.shape == reference.shape
    config = dict(baseline, code_commit=revision(), evaluation_protocol="spatialnet-cpu-contract-v1",
                  architecture=ARCHITECTURE, upstream=UPSTREAM, cpu_samples=2048)
    stats = dict(parameters=sum(p.numel() for p in model.parameters()), roundtrip_max_abs=roundtrip,
                 checkpoint_max_abs=reload_error, finite_gradients=gradients, cpu_forward_backward_s=elapsed,
                 diagnostic_loss=loss.item(), output_shape=list(output.shape), active_frames=int(labels.sum()),
                 untrained=True, empty_unit_energy_loss=fixed_zone_loss(torch.ones_like(output), torch.zeros_like(output)).item())
    checkpoint = dict(id=f"{directory.name}.{path.name}", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    run = create_run(config, "spatialnet-cpu", {"spatialnet_small": {}}, statistics=stats, model=spec,
                     checkpoint=checkpoint, steps=0, environment={"torch": str(torch.__version__), "device": "cpu"},
                     mic_counts=(8,))
    # Short audio is diagnostic-only; no untrained checkpoint is exposed as an experiment model.
    audio = run.parent / "untrained-diagnostic-audio"
    audio.mkdir()
    for name, signal in [("mixture", wave[0,0]), *[(z, output[0,i]) for i,z in enumerate(ZONE_ORDER)],
                         *[(f"{z}-reference", reference[0,i]) for i,z in enumerate(ZONE_ORDER)]]:
        sf.write(audio / f"{name}.wav", signal.detach().numpy() * .25, 16000, subtype="PCM_16")
    return run


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["quality", "acoustics", "spatialnet"])
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print({"quality": quality, "acoustics": acoustic_diagnostics, "spatialnet": spatialnet}[args.check](args.dataset))
