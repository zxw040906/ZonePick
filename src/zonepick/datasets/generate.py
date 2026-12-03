"""按固定随机种子生成可续跑的开发数据分片。"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import platform
import subprocess
import tempfile
from time import perf_counter
from uuid import uuid4

import h5py
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from zonepick.datasets.index import development_speech
from zonepick.datasets import development_v2 as v2
from zonepick.experiments import MAX_FILE, seal_run
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation import convolve
from zonepick.simulation.cabin_rir import RIRConfig, cabin_rir
from zonepick.simulation.car_geometry import load_car_geometry
from zonepick.workbench.splits import speech_identity


SPLITS = ("train", "val", "test")
RATE = 16000
REFERENCE = "physical-M0-reverberant-v1"


def dump(path, value):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".json-") as stage:
        temporary = Path(stage) / path.name
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _speech(roots, speaker, files, rng, length):
    corpus = speaker.split(":")[0]
    pieces, provenance = [], []
    remaining = length
    for index in rng.permutation(len(files))[:24]:
        path = files[index]
        audio, rate = sf.read(roots[corpus] / path, dtype="float32")
        if audio.ndim != 1:
            raise ValueError("Expected mono speech")
        if rate != RATE:
            from math import gcd
            common = gcd(rate, RATE)
            audio = resample_poly(audio, RATE // common, rate // common)
        active = np.flatnonzero(np.abs(audio) > 0.003)
        if not len(active):
            continue
        begin, end = int(active[0]), int(active[-1]) + 1
        if end - begin > remaining:
            begin = int(rng.integers(begin, end - remaining + 1))
            end = begin + remaining
        pieces.append(audio[begin:end])
        provenance.append([path, begin, end])
        remaining -= end - begin
        if remaining == 0:
            return np.concatenate(pieces), provenance
    raise ValueError("Insufficient usable speech for chosen speaker")


def _noise_rows(index, seed):
    with (Path(index) / "noise.jsonl").open() as stream:
        rows = [row for line in stream if (row := json.loads(line))["corpus"] == "dns_noise"
                and row["channel_id"] == "ch01"]
    groups = sorted(rows, key=lambda row: row["noise_recording_id"])
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(groups))
    if len(groups) < 6:
        raise ValueError("Development requires at least six independent noise recordings")
    counts = [len(groups) - 6, 2, 2]
    pools = {}
    offset = 0
    for split, count in zip(SPLITS, counts):
        pools[split] = [groups[i] for i in permutation[offset:offset + count]]
        offset += count
    pools["reserved"] = [groups[i] for i in permutation[offset:]]
    return pools


def _shard(task):
    path, split, start, end, config, roots, speakers, noises, cache = task
    path = Path(path)
    length = config["samples"]
    signature = digest([config, split, start, end])
    if path.exists():
        with h5py.File(path) as stored:
            if (stored.attrs.get("signature") != signature or stored["mixture"].shape != (end-start, 10, length)
                    or stored["reference"].shape != (end-start, 4, length) or len(stored["metadata"]) != end-start):
                raise ValueError(f"Existing shard differs: {path.name}")
            return json.loads(stored.attrs["quality"])
    if "acoustics" in config:
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".shard-") as stage:
            temporary = Path(stage) / path.name
            with h5py.File(temporary, "w") as store:
                quality = v2.write_shard(store, task, _speech)
                store.attrs["signature"] = signature
                store.attrs["quality"] = json.dumps(quality)
            os.link(temporary, path)
        return quality
    geometry = load_car_geometry()
    pools = {language: sorted(s for s in speakers if s.startswith(corpus + ":"))
             for language, corpus in (("zh", "aishell3"), ("en", "librispeech"))}
    # V1 的每个区域按训练、验证和测试集合使用不同的固定声源偏移。
    centers = np.asarray(geometry.seats)
    centers[:, 1] += {"train": -0.06, "val": 0.0, "test": 0.06}[split]
    responses = cabin_rir(geometry, centers, RIRConfig(), cache).responses
    quality = {"scenes": end-start, "peak": 0.0, "max_snr_error_db": 0.0, "languages": {}}
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".shard-") as stage:
        temporary = Path(stage) / path.name
        with h5py.File(temporary, "w") as store:
            kwargs = {"dtype": "f4", "compression": config["compression"]}
            mixture = store.create_dataset("mixture", (end-start, 10, length), chunks=(1, 10, length), **kwargs)
            reference = store.create_dataset("reference", (end-start, 4, length), chunks=(1, 4, length), **kwargs)
            metadata = store.create_dataset("metadata", (end-start,), dtype=h5py.string_dtype())
            for row, i in enumerate(range(start, end)):
                rng = np.random.default_rng(np.random.SeedSequence([config["seed"], SPLITS.index(split), i]))
                language = str(rng.choice(["zh", "en", "mixed"], p=[.4, .4, .2]))
                languages = [language] * 4 if language != "mixed" else list(rng.permutation(["zh", "zh", "en", "en"]))
                filtered = {key: list(rng.permutation(pool)[:4]) for key, pool in pools.items()}
                source_ids = [str(filtered[key].pop()) for key in languages]
                gains = 10 ** (rng.uniform(-6, 6, 4) / 20)
                sources, event = [], []
                for speaker, gain, rir, zone in zip(source_ids, gains, responses, ZONE_ORDER):
                    speech, segments = _speech(roots, speaker, speakers[speaker], rng, length)
                    sources.append(convolve(speech * gain, rir))
                    event.append(dict(speaker=speaker, zone=zone, segments=segments, gain=float(gain)))
                sources = np.stack(sources)
                summed = sources.sum(axis=0)
                snr = [None, -5, 0, 5, 10, 15, 20][int(rng.integers(7))]
                noise_id, measured = None, None
                if snr is not None:
                    recording = noises[int(rng.integers(len(noises)))]
                    noise_id = recording["noise_recording_id"]
                    path_noise = roots["dns_noise"] / recording["path"]
                    offset = int(rng.integers(0, max(1, recording["frames"] - length + 1)))
                    noise, rate = sf.read(path_noise, start=offset, frames=length, dtype="float32")
                    if rate != RATE or len(noise) != length:
                        raise ValueError("Noise must cover the development scene at 16 kHz")
                    noise = convolve(noise, responses[0])
                    signal_power, noise_power = np.mean(summed[0] ** 2), np.mean(noise[0] ** 2)
                    if min(signal_power, noise_power) <= 0:
                        raise ValueError("Zero power during SNR calibration")
                    noise *= np.sqrt(signal_power / noise_power / 10 ** (snr / 10))
                    measured = float(10 * np.log10(signal_power / np.mean(noise[0] ** 2)))
                    summed += noise
                    quality["max_snr_error_db"] = max(quality["max_snr_error_db"], abs(snr - measured))
                scale = min(1.0, 0.99 / np.max(np.abs(summed)))
                mixture[row] = summed * scale
                reference[row] = sources[:, 0] * scale
                quality["peak"] = max(quality["peak"], float(np.max(np.abs(summed * scale))))
                quality["languages"][language] = quality["languages"].get(language, 0) + 1
                metadata[row] = json.dumps(dict(scene_id=f"{split}-{i:06d}", language=language,
                                                snr_db=measured, sources=event, noise_id=noise_id,
                                                reference=REFERENCE, scale=scale))
            store.attrs["signature"] = signature
            store.attrs["quality"] = json.dumps(quality)
        os.link(temporary, path)
    return quality


def _check_pools(manifest):
    """在生成场景前核对说话人、原始录音、噪声组和房间实例的划分。"""
    speakers, noise = manifest["speakers"], manifest["noise"]
    if set(speakers) != set(SPLITS) or not set(SPLITS) <= noise.keys():
        raise ValueError("Expected train/val/test resource pools")
    seen_speakers, seen_audio, seen_noise = set(), set(), set()
    for split in SPLITS:
        entries, audio_ids = speakers[split], set()
        for speaker, files in entries.items():
            corpus = speaker.split(":")[0]
            for relative in files:
                identity, audio, _ = speech_identity(relative, corpus)
                if identity != speaker:
                    raise ValueError("Speech identity disagrees with the resource pool")
                audio_ids.add(audio)
        for corpus in ("librispeech:", "aishell3:"):
            if sum(key.startswith(corpus) for key in entries) < 4:
                raise ValueError("Each development or frozen set needs four speakers per corpus")
        if set(entries) & seen_speakers or audio_ids & seen_audio:
            raise ValueError("Speech pool leakage")
        seen_speakers.update(entries)
        seen_audio.update(audio_ids)
        recordings = {record["noise_recording_id"] for record in noise[split]}
        if not recordings or recordings & seen_noise:
            raise ValueError("Missing noise pool or overlapping recordings")
        for record in noise[split]:
            path = Path(record["path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Noise path must stay inside the configured root")
        seen_noise.update(recordings)
    if len(set(manifest["room_instance"].values())) != len(SPLITS):
        raise ValueError("Expected three distinct room instance IDs")


def generate(roots, index, output, version, counts, seed, seconds, workers, shard_size, compression,
             *, dry_run=False, frozen_split=None, frozen_hash=None, acoustics=None, store_m9=False):
    if (len(counts) != len(SPLITS) or any(type(value) is not int or value <= 0 for value in (*counts, workers, shard_size))
            or seconds <= 0 or seed < 0):
        raise ValueError("Expected positive scene counts, seconds, workers and shard size")
    samples = round(RATE * seconds)
    if samples < 1:
        raise ValueError("Duration rounds to zero samples")
    randomized = version in v2.VERSIONS
    budgets = {"smoke_v1": 100, "pilot_v1": 1000, "smoke_v2": 100,
               "pilot_v2": 1000, "small_v2": 10000}
    development = version in budgets
    if development and sum(counts) > budgets[version]:
        raise ValueError("Scene count exceeds the declared development version budget")
    if development and Path(output).resolve().parent == Path("data/scenes").resolve() and Path(output).name != version:
        raise ValueError("Development version must match its dataset directory")
    if (acoustics is not None or store_m9) and not randomized:
        raise ValueError("V2 settings require smoke_v2, pilot_v2 or small_v2")
    config = dict(dataset_version=version, seed=seed, sample_rate=RATE, samples=samples,
                  counts=dict(zip(SPLITS, counts)), shard_size=shard_size, compression=compression,
                  evaluation_protocol=REFERENCE, domain="simulated_shoebox", development_validation=development)
    waveform_channels = 18 if store_m9 else 14
    if randomized:
        config.update(acoustics={**v2.PROTOCOL, **(acoustics or {})}, store_m9=store_m9)
        v2.validate_protocol(config["acoustics"])
        if samples < 2 * v2.FRAME or workers > 8:
            raise ValueError("V2 requires at least 40 ms and at most eight workers")
    estimate = sum(counts) * waveform_channels * samples * 4
    if dry_run:
        return {"scenes": sum(counts), "uncompressed_waveform_bytes": estimate, "config": config}
    if not development and (not frozen_split or not frozen_hash):
        raise ValueError("Formal generation requires an approved frozen manifest and its SHA-256")
    if development and (frozen_split or frozen_hash):
        raise ValueError("Smoke/Pilot use the development pool")
    started = perf_counter()
    roots = {key: Path(value) for key, value in roots.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if development:
            speakers, reserved = development_speech(index, seed=seed)
            noise = _noise_rows(index, seed)
            if randomized:
                noise = v2.noise_pools(index, seed, samples, noise)
            manifest = dict(speakers=speakers, reserved_speakers=reserved, noise=noise,
                            room_instance={split: f"cabin-v0-{split}" for split in SPLITS})
        else:
            manifest = json.loads(Path(frozen_split).read_text())
            if digest(manifest) != frozen_hash or manifest.get("dataset_version") != version:
                raise ValueError("Frozen split digest or version differs")
            speakers, noise = manifest["speakers"], manifest["noise"]
            reserved = manifest.get("reserved_speakers", {})
        _check_pools(manifest)
        config["split_hash"] = digest(manifest)
        config["code_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        config_path = output / "dataset_config.json"
        if config_path.exists():
            original = json.loads(config_path.read_text())
            # 核对已写入的数据配置时忽略提交号，允许在文档更新后继续生成。
            for field in set(original) | set(config):
                if field != "code_commit" and original.get(field) != config.get(field):
                    raise ValueError(f"Existing dataset configuration differs: {field}")
            if digest(json.loads((output / "split_manifest.json").read_text())) != config["split_hash"]:
                raise ValueError("Stored split manifest differs")
            config = original
        else:
            dump(output / "split_manifest.json", manifest)
            dump(config_path, config)
        tasks = []
        pending = set()
        total = 0
        for split, count in zip(SPLITS, counts):
            directory = output / split
            directory.mkdir(exist_ok=True)
            for start in range(0, count, shard_size):
                path = directory / f"{start:06d}.h5"
                if not path.exists():
                    pending.add(path)
                    total += min(count, start + shard_size) - start
                tasks.append((path, split, start, min(count, start + shard_size), config,
                              roots, speakers[split], noise[split], "data/rir/simulated"))
        if shutil.disk_usage(output).free < total * waveform_channels * samples * 4:
            raise OSError("Free space is below the remaining uncompressed waveform estimate")
        executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
        with executor as pool:
            reports = []
            written = completed = new_completed = 0
            last_notice = started
            for task, report in zip(tasks, pool.map(_shard, tasks) if pool else map(_shard, tasks)):
                reports.append(report)
                completed += report["scenes"]
                if task[0] in pending:
                    new_completed += report["scenes"]
                written += task[0].stat().st_size
                now = perf_counter()
                if randomized and (now - last_notice >= 10 or completed == sum(counts)):
                    import sys
                    speed = new_completed / (now - started)
                    eta = (sum(counts)-completed)/speed if speed else None
                    print(f"{version} {completed}/{sum(counts)} {speed:.2f} scenes/s "
                          f"{written / 1e9:.2f} GB ETA {round(eta) if eta is not None else 'unknown'}s",
                          file=sys.stderr, flush=True)
                    last_notice = now
        elapsed = perf_counter() - started
        participants = [set(group) for group in speakers.values()] + [set().union(*reserved.values())]
        recordings = [{rid for source in group.values() for rid in source}
                      for group in speakers.values()]
        noise_ids = [{record["noise_recording_id"] for record in group} for group in noise.values()]
        quality = dict(scenes=sum(q["scenes"] for q in reports), newly_generated=total,
                       elapsed_seconds=elapsed, new_scenes_per_second=total / elapsed,
                       bytes=sum(task[0].stat().st_size for task in tasks),
                       peak=max(q["peak"] for q in reports),
                       max_snr_error_db=max(q["max_snr_error_db"] for q in reports),
                       speaker_overlap=sum(map(len, participants)) - len(set.union(*participants)),
                       speech_path_overlap=sum(map(len, recordings)) - len(set.union(*recordings)),
                       noise_recording_overlap=sum(map(len, noise_ids)) - len(set.union(*noise_ids)),
                       speakers={split: len(speakers[split]) for split in SPLITS},
                       languages={key: sum(q["languages"].get(key, 0) for q in reports)
                                  for key in ("zh", "en", "mixed")})
        if any(quality[field] for field in ("speaker_overlap", "speech_path_overlap", "noise_recording_overlap")):
            raise ValueError("Cross-set resource overlap")
        if randomized:
            quality.update(v2.aggregate(reports, tasks))
        if total or not (output / "dataset_info.json").exists():
            dump(output / "quality_report.json", quality)
            dump(output / "dataset_info.json", {"config": config, "quality": quality})
        import pyroomacoustics
        publication = create_run(config, "generation", {}, statistics=quality,
                                 environment={"h5py": h5py.__version__, "pyroomacoustics": pyroomacoustics.__version__})
        return {"run": str(publication), "quality": quality}


def publication_metadata(config, run_id, date, algorithms, environment, model, checkpoint,
                         steps, status, mic_counts):
    return dict(
        run_id=run_id, date=date, code_commit=config["code_commit"],
        dataset_version=config["dataset_version"], split_hash=config["split_hash"],
        evaluation_protocol=config["evaluation_protocol"], mic_counts=list(mic_counts),
        algorithms=algorithms, model=model or {}, checkpoint=checkpoint, seed=config["seed"],
        environment={"python": platform.python_version(), "numpy": np.__version__, **(environment or {})},
        training_steps=steps, splits=config["counts"], status=status,
        development_validation=config["development_validation"],
    )


def create_run(config, stage, algorithms, *, statistics=None, environment=None, model=None,
               checkpoint=None, steps=None, status="completed", tables=None, crosstalk=None, mic_counts=(8, 6, 4, 3, 2), publication_run=None):
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("Asia/Hong_Kong"))
    run_id = f"{stage}-{now:%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    if publication_run is not None:
        run_id = Path(publication_run).name
    output = Path(publication_run or Path("runs") / run_id) / "publication"
    output.mkdir(parents=True)
    metadata = publication_metadata(config, run_id, now.date().isoformat(), algorithms, environment,
                                    model, checkpoint, steps, status, mic_counts)
    for name, value in (("config", config), ("metadata", metadata),
                        ("crosstalk_matrix", crosstalk)):
        if value is not None:
            dump(output / f"{name}.json", value)
    for name, rows in (tables or {}).items():
        import csv
        if rows:
            with (output / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            path = output / name
            if name == "per_scene_metrics.csv" and path.stat().st_size > MAX_FILE:
                size = path.stat().st_size
                path.replace(output.parent / name)
                statistics = dict(statistics or {}, per_scene_publication="aggregated_only_file_limit",
                                  per_scene_row_count=len(rows), per_scene_local_bytes=size)
    if statistics is not None:
        dump(output / "statistics.json", statistics)
    seal_run(output)
    return output
