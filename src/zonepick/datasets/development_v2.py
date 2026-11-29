"""随机生成 V2 开发场景，并记录分片质量指标。"""
from dataclasses import asdict, replace
import json
from math import gcd
from pathlib import Path
import time

import h5py
import numpy as np
import soundfile as sf
from scipy.signal import oaconvolve, resample_poly

from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation.cabin_rir import RIRConfig, cabin_rir
from zonepick.simulation.car_geometry import load_car_geometry


VERSIONS = frozenset({"smoke_v2", "pilot_v2", "small_v2"})
RATE = 16000
FRAME = 320
SPLITS = ("train", "val", "test")
PROTOCOL = {
    "id": "development-acoustics-v2",
    "speaker_probabilities": [.125, .1875, .1875, .5],
    "mouth_half_width_m": [.13, .14, .10],
    "mic_jitter_m": .008,
    "room_scales": [[1., 1., 1.], [1.04, 1.05, 1.03]],
    "absorption_by_split": {"train": [.35, .55], "val": [.42, .62], "test": [.48, .68]},
    "reflection_order": 4,
    "snr_db": [None, -5, 0, 5, 10, 15, 20],
    "activity_frame_samples": FRAME,
    "activity_relative_db": -35,
}


def validate_protocol(protocol):
    if protocol["id"] != PROTOCOL["id"] or protocol["activity_frame_samples"] != FRAME:
        raise ValueError("The V2 protocol ID and activity frame size are fixed")
    probabilities = np.asarray(protocol["speaker_probabilities"])
    if (probabilities.shape != (4,) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1)):
        raise ValueError("Expected four normalized speaker probabilities")
    half_width = np.asarray(protocol["mouth_half_width_m"])
    scales = np.asarray(protocol["room_scales"])
    if (half_width.shape != (3,) or not np.all((half_width >= 0) & (half_width <= [.2,.2,.2]))
            or scales.ndim != 2 or scales.shape[1] != 3 or not len(scales)
            or not np.all((scales >= .95) & (scales <= 1.2))
            or not 0 <= protocol["mic_jitter_m"] <= .02):
        raise ValueError("Cabin geometry parameters exceed supported bounds")
    if not np.isfinite(protocol["activity_relative_db"]) or protocol["activity_relative_db"] >= 0:
        raise ValueError("Activity threshold must be negative dB")
    conditions = protocol["absorption_by_split"]
    if (set(conditions) != set(SPLITS) or any(not values for values in conditions.values())
            or any(not 0 <= value <= 1 for values in conditions.values() for value in values)
            or sum(map(len, map(set, conditions.values()))) != len(set().union(*conditions.values()))):
        raise ValueError("Expected valid, disjoint absorption conditions for each split")


def noise_pools(index, seed, samples, dns):
    """按车辆组隔离实测噪声，并沿用 V1 的 DNS 噪声预留划分。"""
    groups = {}
    frames = samples / RATE
    for line in (Path(index) / "noise.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["corpus"] not in ("mcvampire", "cavemove") or row["kind"] not in ("driving", "ventilation"):
            continue
        if row["frames"] / row["sample_rate"] >= frames and row.get("speed_kph") != 0:
            group = row["session_group"]
            groups.setdefault(group, []).append(dict(row, noise_recording_id=group))
    order = sorted(groups)
    if len(order) < 4:
        raise ValueError("Expected at least four independent measured-noise vehicle groups")
    order = np.random.default_rng(seed).permutation(order)
    indices = {"val": order[:1], "test": order[1:2], "train": order[2:-1], "reserved": order[-1:]}
    return {split: [*dns[split], *(row for i in ids for row in groups[i])]
            for split, ids in indices.items()}


def sample_geometry(rng, protocol):
    base = load_car_geometry()
    scale = np.asarray(protocol["room_scales"][int(rng.integers(len(protocol["room_scales"])))])
    def scale_points(coordinates):
        return tuple(tuple(float(x) for x in np.asarray(point) * scale) for point in coordinates)

    bounds = tuple(np.asarray(base.zones.dimensions) * scale)
    dividers = tuple(np.asarray(base.zones.dividers) * scale[:2])
    zones = replace(base.zones, dimensions=bounds, dividers=dividers,
                    representatives=scale_points(base.zones.representatives))
    mics = tuple(zones.check_point(p) for p in
                 np.asarray(scale_points(base.microphones)) + rng.uniform(-protocol["mic_jitter_m"],
                                                                    protocol["mic_jitter_m"], (10, 3)))
    layouts = tuple(replace(layout, microphone_positions=tuple(mics[int(id_[1:])] for id_ in layout.channel_ids))
                    for layout in base.layouts)
    return replace(base, zones=zones, microphones=mics, seats=scale_points(base.seats),
                   source_candidates=tuple(scale_points(group) for group in base.source_candidates), layouts=layouts)


def mix_sources(sources, zone_ids, noise, *, interference=()):
    """对混合信号中的同一批时间对齐分量按区求和，构造四路参考。"""
    zero = np.zeros_like(noise)
    zones = np.stack([sum((x for x, zone in zip(sources, zone_ids) if zone == z), zero)
                      for z in ZONE_ORDER])
    return zones.sum(axis=0) + noise + sum(interference, zero), zones


def _convolve(signal, response):
    return oaconvolve(signal[None], response.astype("float32"), axes=-1)[:, :signal.size]


def _power(signal):
    return float(np.mean(np.square(signal, dtype=np.float64)))


def _render_noise(row, roots, duration, rng):
    rate = row["sample_rate"]
    length = -(-duration * rate // RATE)
    offset = int(rng.integers(row["frames"] - length + 1))
    signal, actual = sf.read(roots[row["corpus"]] / row["path"], start=offset, frames=length,
                             dtype="float32", always_2d=True)
    if actual != rate or len(signal) != length:
        raise ValueError("Noise index no longer matches recording")
    channel = int(rng.integers(signal.shape[1]))
    signal = signal[:, channel]
    if rate != RATE:
        common = gcd(rate, RATE)
        signal = resample_poly(signal, RATE // common, rate // common)
    return signal[:duration], channel, offset


def _activity(signal, threshold=-35):
    padded = np.pad(signal, (0, (-len(signal)) % FRAME))
    powers = np.mean(padded.reshape(-1, FRAME) ** 2, axis=1)
    peak = powers.max()
    return (powers >= peak * 10 ** (threshold / 10)) if peak else np.zeros(len(powers), dtype=bool)


def _intervals(mask, length):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(a * FRAME), min(int(b * FRAME), length)] for a, b in zip(edges[::2], edges[1::2])]


def _schedule(size, length, rng):
    mode = str(rng.choice(["continuous", "overlap", "staggered", "alternating", "pause"]))
    if mode == "continuous":
        return mode, [[(0, length)] for _ in range(size)]
    if mode == "alternating":
        edges = np.linspace(0, length, size + 1, dtype=int)
        return mode, [[(int(edges[i]), int(edges[i+1]))] for i in range(size)]
    if mode == "staggered":
        return mode, [[(int(i * length * .12), int(min(length, (i*.12+.54)*length)))]
                      for i in range(size)]
    if mode == "pause":
        return mode, [[(0, int(.38*length)), (int(.53*length), length)] for _ in range(size)]
    return mode, [[(int(rng.uniform(0, .14)*length), int(rng.uniform(.78, 1)*length))]
                  for _ in range(size)]


def _sample_mouth_positions(geometry, zone_indices, protocol, rng):
    # 在对应座位的口部参考点附近采样，并检查区域归属和最小间距。
    positions = []
    for zone_index in zone_indices:
        center = geometry.zones.representatives[zone_index]
        while True:
            candidate = geometry.zones.check_point(np.asarray(center) +
                                                   rng.uniform(-1, 1, 3) * protocol["mouth_half_width_m"])
            if (geometry.zones.zone_id(candidate) == ZONE_ORDER[zone_index]
                    and min(np.linalg.norm(np.asarray(candidate) - mic) for mic in geometry.microphones) > .10
                    and all(np.linalg.norm(np.asarray(candidate) - point) > .18 for point in positions)):
                positions.append(candidate)
                break
    return positions


def _sample_speech(assignment, positions, length, threshold, roots, speakers, speech, rng):
    size = len(assignment)
    mode, intervals = _schedule(size, length, rng)
    language = str(rng.choice(["zh", "en"] if size == 1 else ["zh", "en", "mixed"]))
    languages = [language] * size if language != "mixed" else ["zh", "en"] + list(rng.choice(["zh", "en"], size - 2))
    rng.shuffle(languages)
    pools = {key: [s for s in speakers if s.startswith(corpus + ":")]
             for key, corpus in (("zh", "aishell3"), ("en", "librispeech"))}
    sequences, sources = [], []
    used = set()
    for zone, point, lang, windows in zip(assignment, positions, languages, intervals):
        chosen = str(rng.choice([name for name in pools[lang] if name not in used]))
        used.add(chosen)
        signal = np.zeros(length, dtype="float32")
        gain_db = float(rng.uniform(-6, 6))
        gain = 10 ** (gain_db / 20)
        clips = []
        for start, end in windows:
            samples, paths = speech(roots, chosen, speakers[chosen], rng, end - start)
            signal[start:end] = samples * gain
            clips.append(dict(start=start, end=end, segments=paths))
        sequences.append(signal)
        sources.append(dict(speaker=chosen, zone=zone, position=point, gain_db=gain_db,
                            clips=clips, activity_intervals=_intervals(_activity(signal, threshold), length)))
    return sequences, sources, mode, language


def _sample_noise(geometry, snr, length, roots, noises, rng):
    noise_positions, noise_signals, noise_records = [], [], []
    if snr is not None:
        # 在前部和后部设置独立噪声位置，分别计算到阵列的传播响应。
        count = 1 if rng.random() < .65 else 2
        eligible = [r for r in noises if r["frames"] >= -(-length * r["sample_rate"] // RATE)]
        measured = [r for r in eligible if r["corpus"] != "dns_noise"]
        for k in range(count):
            candidates = measured if measured and rng.random() < .85 else eligible
            row = candidates[int(rng.integers(len(candidates)))]
            x, y, z = geometry.zones.dimensions
            point = (.29*x, .22*y, .72*z) if k == 0 else (.68*x, .87*y, .58*z)
            noise_positions.append(point)
            signal, channel, offset = _render_noise(row, roots, length, rng)
            noise_signals.append(signal)
            noise_records.append(dict(kind=row["kind"], corpus=row["corpus"], path=row["path"],
                                      session=row["noise_recording_id"], channel_index=channel,
                                      offset=offset, position=point))
    return noise_positions, noise_signals, noise_records


def event(split, number, config, roots, speakers, noises, speech):
    """生成单个场景，确保语音、噪声和参考信号共用同一时间轴。"""
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], SPLITS.index(split), number, 2]))
    protocol = config["acoustics"]
    length = config["samples"]
    threshold = protocol["activity_relative_db"]
    geometry = sample_geometry(rng, protocol)
    size = int(rng.choice([1, 2, 3, 4], p=protocol["speaker_probabilities"]))
    zone_indices = rng.choice(4, size=size, replace=False)
    assignment = [ZONE_ORDER[i] for i in zone_indices]
    speech_positions = _sample_mouth_positions(geometry, zone_indices, protocol, rng)
    speech_signals, sources, mode, language = _sample_speech(
        assignment, speech_positions, length, threshold, roots, speakers, speech, rng
    )
    snr_options = protocol["snr_db"]
    target_snr = snr_options[int(rng.integers(len(snr_options)))]
    noise_positions, noise_signals, noise_records = _sample_noise(
        geometry, target_snr, length, roots, noises, rng
    )
    positions = speech_positions + noise_positions
    sequences = speech_signals + noise_signals
    rir = RIRConfig(absorption=float(rng.choice(protocol["absorption_by_split"][split])),
                    max_order=protocol["reflection_order"])
    started = time.perf_counter()
    result = cabin_rir(geometry, positions, rir)
    rir_seconds = time.perf_counter() - started
    rendered = [_convolve(signal, response) for signal, response in zip(sequences, result.responses)]
    clean = np.stack(rendered[:size])
    noise = np.zeros_like(clean[0])
    noise_gain = None
    if noise_records:
        noise = np.sum(rendered[size:], axis=0)
        speech_power_m0 = _power(clean[:, 0].sum(axis=0))
        noise_power_m0 = max(_power(noise[0]), 1e-30)
        target_power_ratio = 10 ** (target_snr / 10)
        noise_gain = (speech_power_m0 / noise_power_m0 / target_power_ratio) ** .5
        noise *= noise_gain
    mixture, zones = mix_sources(clean, assignment, noise)
    gain = min(1., .985 / max(float(np.max(np.abs(mixture))), 1e-20))
    mixture *= gain
    zones *= gain
    reference_m0 = zones[:, 0]
    activity = np.stack([_activity(row, threshold) for row in reference_m0])
    emission = np.stack([_activity(s, threshold) for s in speech_signals])
    mixture_peak = float(np.max(np.abs(mixture)))
    additive = float(np.max(np.abs(mixture - (clean.sum(axis=0) + noise) * gain)))
    measured_snr = None
    if noise_records:
        measured_snr = 10 * np.log10(_power(reference_m0.sum(axis=0)) / _power(noise[0] * gain))
    sir = {}
    for i, zone in enumerate(ZONE_ORDER):
        target = _power(reference_m0[i])
        interference = _power(np.delete(reference_m0, i, axis=0).sum(axis=0))
        sir[zone] = float(10 * np.log10(target / interference)) if min(target, interference) > 0 else None
    invalid_waveform = not np.isfinite(mixture).all() or not np.isfinite(reference_m0).all()
    invalid_snr = target_snr is not None and (
        not np.isfinite(measured_snr) or abs(measured_snr - target_snr) > 1e-4
    )
    nonzero_empty_zone = any(
        np.any(reference) for zone, reference in zip(ZONE_ORDER, reference_m0)
        if zone not in assignment
    )
    if invalid_waveform or mixture_peak >= 1 or additive > 2e-6 or invalid_snr or nonzero_empty_zone:
        raise RuntimeError("V2 scene waveform or label invariant failed")
    metadata = dict(scene_id=f"{split}-{number:06d}", language=language, sources=sources,
                    snr_db=float(measured_snr) if measured_snr is not None else None, target_snr_db=target_snr,
                    sir_db=sir, noise_id="+".join(sorted({n["session"] for n in noise_records})) or None,
                    noise=noise_records, noise_gain=noise_gain, reference=config["evaluation_protocol"], scale=gain,
                    geometry=geometry.to_dict(), rir=asdict(rir), rir_id=result.cache_id,
                    rir_seconds=rir_seconds, mode=mode, occupied=list(assignment),
                    overlap=float(np.mean(emission.sum(axis=0) > 1)), activity_ratio=float(emission.any(axis=0).mean()),
                    additive_error=additive)
    return mixture, reference_m0, zones[:, 9], activity, metadata, mixture_peak


def write_shard(store, task, speech):
    from collections import Counter

    _, split, start, end, config, roots, speakers, noises, _ = task
    length = config["samples"]
    n = end-start
    kwargs = dict(dtype="f4", compression=config["compression"], fletcher32=True)
    mixture = store.create_dataset("mixture", (n,10,length), chunks=(1,10,length), **kwargs)
    reference = store.create_dataset("reference", (n,4,length), chunks=(1,4,length), **kwargs)
    native = store.create_dataset("reference_m9", (n,4,length), chunks=(1,4,length), **kwargs) if config["store_m9"] else None
    activity = store.create_dataset("activity", (n,4,-(-length//FRAME)), dtype="?")
    records = store.create_dataset("metadata", (n,), dtype=h5py.string_dtype())
    summary = dict(scenes=n, peak=0., max_snr_error_db=0., additive_error=0., rir_seconds=0.,
                   overlap_sum=0., activity_sum=0.)
    counters = {key: Counter() for key in ("languages", "speakers_per_scene", "occupancy",
                                            "snr", "noise_types", "schedules", "absorption", "overlap_bins")}
    rir_ids, identities, locations, noise_groups = set(), set(), set(), set()
    for i in range(n):
        mix, ref, m9, active, meta, peak = event(split, start+i, config, roots, speakers, noises, speech)
        mixture[i], reference[i], activity[i] = mix, ref, active
        if native is not None:
            native[i] = m9
        records[i] = json.dumps(meta, allow_nan=False, separators=(",", ":"))
        summary["peak"] = max(peak, summary["peak"])
        summary["additive_error"] = max(meta["additive_error"], summary["additive_error"])
        if meta["target_snr_db"] is not None:
            summary["max_snr_error_db"] = max(summary["max_snr_error_db"], abs(meta["target_snr_db"] - meta["snr_db"]))
        summary["rir_seconds"] += meta["rir_seconds"]
        summary["overlap_sum"] += meta["overlap"]
        summary["activity_sum"] += meta["activity_ratio"]
        counters["languages"][meta["language"]] += 1
        counters["speakers_per_scene"][str(len(meta["sources"]))] += 1
        counters["occupancy"].update(meta["occupied"])
        counters["snr"][str(meta["target_snr_db"]).replace("-", "minus")] += 1
        counters["noise_types"].update([noise["kind"] for noise in meta["noise"]] or ["clean"])
        counters["schedules"][meta["mode"]] += 1
        counters["absorption"][str(meta["rir"]["absorption"])] += 1
        counters["overlap_bins"][str(min(9, int(meta["overlap"]*10)))] += 1
        rir_ids.add(meta["rir_id"])
        for source in meta["sources"]:
            identities.add(source["speaker"])
            locations.update(f"{source['speaker'].split(':')[0]}:{segment[0]}"
                             for clip in source["clips"] for segment in clip["segments"])
        noise_groups.update(noise["session"] for noise in meta["noise"])
    summary.update(counters)
    store.attrs["evidence"] = json.dumps(dict(rir_ids=sorted(rir_ids), identities=sorted(identities),
                                              locations=sorted(locations), noise_groups=sorted(noise_groups)))
    return summary


def verify_shard(store, config, split, start, end):
    """回读分片触发 HDF5 校验，并核对波形形状与场景编号。"""
    n, length = end-start, config["samples"]
    names = {"mixture": (n,10,length), "reference": (n,4,length),
             "activity": (n,4,-(-length//FRAME))}
    if config["store_m9"]:
        names["reference_m9"] = (n,4,length)
    for name, shape in names.items():
        if store[name].shape != shape:
            raise ValueError(f"Wrong {name} shape in persisted shard")
    for i, raw in enumerate(store["metadata"]):
        meta = json.loads(raw)
        if meta["scene_id"] != f"{split}-{start+i:06d}":
            raise ValueError("Persisted scene IDs disagree with shard")
        for name in ("mixture", "reference", *(("reference_m9",) if config["store_m9"] else ())):
            signal = store[name][i]
            if not np.isfinite(signal).all() or (name == "mixture" and np.max(np.abs(signal)) >= 1):
                raise ValueError("Persisted waveform invariant failed")
            if name != "mixture":
                empty = [j for j,z in enumerate(ZONE_ORDER) if z not in meta["occupied"]]
                if np.any(signal[empty]):
                    raise ValueError("Empty reference contains persisted samples")


def aggregate(reports, tasks):
    from collections import Counter

    keys = ("speakers_per_scene", "occupancy", "snr", "noise_types", "schedules", "absorption", "overlap_bins")
    result = {}
    for key in keys:
        counts = Counter()
        for report in reports:
            counts.update(report[key])
        result[key] = dict(counts)
    n = sum(report["scenes"] for report in reports)
    fields = ("rir_ids", "identities", "locations", "noise_groups")
    splits = {split: {field: set() for field in fields} for split in SPLITS}
    for task in tasks:
        with h5py.File(task[0]) as shard:
            evidence = json.loads(shard.attrs["evidence"])
        for key, values in evidence.items():
            splits[task[1]][key].update(values)
    for field in fields:
        pools = [splits[s][field] for s in SPLITS]
        result[f"observed_{field}_overlap"] = sum(map(len, pools))-len(set.union(*pools))
        if result[f"observed_{field}_overlap"]:
            raise ValueError(f"Cross-split overlap in persisted {field}")
    result.update(overlap_mean=sum(r["overlap_sum"] for r in reports)/n,
                  activity_mean=sum(r["activity_sum"] for r in reports)/n,
                  rir_cpu_seconds=sum(r["rir_seconds"] for r in reports),
                  additive_error_max=max(r["additive_error"] for r in reports))
    return result
