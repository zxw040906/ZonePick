"""Index local speech, noise and measured RIRs with stable content digests."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import soundfile as sf

from zonepick.simulation.cavemove import index_recordings
from zonepick.workbench.noise import list_local_recordings
from zonepick.workbench.splits import SplitConfig, build_split, speech_identity


def _info(path):
    info = sf.info(path)
    if not info.frames or not info.channels or not info.samplerate:
        raise ValueError(f"Invalid audio header: {path}")
    return dict(sample_rate=info.samplerate, frames=info.frames, channels=info.channels)


def _speech(roots):
    for corpus, suffix, language in (("librispeech", "flac", "en"), ("aishell3", "wav", "zh")):
        root = roots[corpus]
        for path in sorted(root.rglob(f"*.{suffix}")):
            relative = path.relative_to(root).as_posix()
            speaker, audio, original = speech_identity(relative, corpus)
            yield dict(corpus=corpus, path=relative, speaker_id=speaker, audio_id=audio,
                       original_subset=original, language=language, **_info(path))


def _acoustics(roots):
    if "cavemove" in roots:
        yield from index_recordings(roots["cavemove"])
    if "mcvampire" in roots:
        root = roots["mcvampire"]
        for folder, kind in (("ir", "rir"), ("driving_noise", "driving")):
            for path in sorted((root / folder).glob("*.wav")):
                yield dict(corpus="mcvampire", path=path.relative_to(root).as_posix(),
                           kind=kind, source_version="1.0", array="mcvampire_native",
                           source_position_code=path.stem if kind == "rir" else None,
                           session_group="mcvampire:vehicle", session_granularity="vehicle",
                           domain="measured_native_array", target_array_registered=False,
                           **_info(path))
    if "dns_rirs" in roots:
        root = roots["dns_rirs"]
        for path in sorted(root.rglob("*.wav")):
            yield dict(corpus="dns_rirs", path=path.relative_to(root).as_posix(), kind="rir",
                       source_version="unverified", target_array_registered=False, **_info(path))
    if "dns_noise" in roots:
        root = roots["dns_noise"]
        for recording in list_local_recordings(root):
            infos = [_info(path) for path in recording.paths]
            if any(info != infos[0] or info["channels"] != 1 for info in infos):
                raise ValueError("Unsynchronized DNS recording channels")
            for channel, path, info in zip(recording.channel_ids, recording.paths, infos):
                yield dict(corpus="dns_noise", path=path.relative_to(root).as_posix(),
                           kind="ambient", source_version="unverified",
                           noise_recording_id=recording.noise_recording_id, channel_id=channel,
                           target_array_registered=False, **info)


def build_index(roots, output):
    roots = {name: Path(path) for name, path in roots.items()}
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".resources-") as staging:
        temporary = Path(staging) / "index"
        temporary.mkdir()
        acoustics = list(_acoustics(roots))
        streams = {
            "speech": _speech(roots),
            "rir": (row for row in acoustics if row["kind"].endswith("rir")),
            "noise": (row for row in acoustics if not row["kind"].endswith("rir")),
        }
        tables = {}
        for name, rows in streams.items():
            digest = hashlib.sha256()
            count = 0
            with (temporary / f"{name}.jsonl").open("wb") as stream:
                for row in rows:
                    line = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
                    stream.write(line)
                    digest.update(line)
                    count += 1
            if not count:
                raise ValueError(f"Empty resource table: {name}")
            tables[name] = dict(count=count, sha256=digest.hexdigest())
        inventory = dict(version="resource-index-v1", tables=tables)
        (temporary / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
        os.rename(temporary, output)
    return inventory


def development_speech(index, *, seed=42):
    """Reserve LibriSpeech official dev/test and a separate AISHELL speaker pool."""
    with (Path(index) / "speech.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    result = {split: {} for split in ("train", "val", "test")}
    reserved = {}
    for corpus in ("librispeech", "aishell3"):
        entries = [row for row in rows if row["corpus"] == corpus]
        if corpus == "librispeech":
            available = [row["path"] for row in entries if row["original_subset"] == "train-clean-100"]
            reserved[corpus] = sorted(row["speaker_id"] for row in entries
                                      if row["original_subset"] != "train-clean-100")
            reserved[corpus] = sorted(set(reserved[corpus]))
        else:
            holdout = build_split([row["path"] for row in entries], corpus,
                                   SplitConfig(0.85, 0, 0.15, seed), corpus=corpus)
            available = holdout.paths_for("train")
            reserved[corpus] = sorted(holdout.splits["test"])
        development = build_split(available, corpus, SplitConfig(0.8, 0.1, 0.1, seed), corpus=corpus)
        for split, speakers in development.splits.items():
            result[split].update(speakers)
    groups = [set(speakers) for speakers in result.values()] + [set().union(*reserved.values())]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError("Development/reserved speaker leakage")
    return result, reserved
