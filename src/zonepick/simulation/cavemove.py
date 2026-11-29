"""Read CAVEMOVE v4 on its original eight-channel measured arrays."""
from pathlib import Path
import re

import numpy as np
import soundfile as sf


KINDS = {"IRs": "rir", "radio_IRs": "radio_rir", "noise": "driving",
         "ventilation": "ventilation", "uncontrolled_conditions": "uncontrolled"}


def index_recordings(root):
    root = Path(root)
    for path in sorted(root.glob("*/*/*/*.wav")):
        vehicle, array, folder, name = path.relative_to(root).parts
        if folder not in KINDS or array not in {"array", "distributed"}:
            raise ValueError(f"Unrecognized CAVEMOVE recording layout: {name}")
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 8 or not info.frames:
            raise ValueError(f"Unexpected CAVEMOVE audio format: {name}")
        window = re.search(r"(?:^|_)w([0-3])(?:_|\.|$)", name)
        speed = re.match(r"s(\d+)_", name)
        kind = KINDS[folder]
        yield dict(
            corpus="cavemove", source_version="4", path=path.relative_to(root).as_posix(),
            vehicle=vehicle, array=array, kind=kind, sample_rate=info.samplerate,
            frames=info.frames, channels=info.channels, channel_ids=list(range(1, 9)),
            session_group=f"cavemove:{vehicle}", session_granularity="vehicle",
            source_position_code=name.split("_")[0] if kind in {"rir", "radio_rir"} else None,
            window_configuration=int(window[1]) if window else None,
            speed_kph=int(speed[1]) if speed else None, domain="measured_native_array",
            target_array_registered=False,
        )


def read_recording(root, recording, *, frames=-1):
    root = Path(root).resolve()
    path = (root / recording["path"]).resolve()
    if not path.is_relative_to(root) or recording["corpus"] != "cavemove":
        raise ValueError("Expected a CAVEMOVE recording inside the configured root")
    audio, rate = sf.read(path, frames=frames, always_2d=True, dtype="float32")
    if rate != 16000 or not len(audio) or audio.shape[1] != 8 or not np.isfinite(audio).all():
        raise ValueError("Invalid CAVEMOVE waveform")
    return audio.T, rate
