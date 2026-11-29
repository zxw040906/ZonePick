"""Free-field and deterministic shoebox cabin responses on the master array."""

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from zonepick.simulation import free_field_rir
from zonepick.simulation.car_geometry import MIC_IDS


@dataclass(frozen=True)
class RIRConfig:
    backend: str = "shoebox"
    sample_rate: int = 16000
    sound_speed: float = 343.0
    absorption: float = 0.45
    max_order: int = 4
    seed: int = 0

    def validate(self):
        if (self.backend not in {"free_field", "shoebox"}
                or type(self.sample_rate) is not int or self.sample_rate <= 0
                or not np.isfinite(self.sound_speed) or self.sound_speed <= 0
                or not 0 <= self.absorption <= 1
                or type(self.max_order) is not int or self.max_order < 0
                or type(self.seed) is not int or self.seed < 0):
            raise ValueError("Invalid cabin RIR configuration")


@dataclass(frozen=True)
class RIRResult:
    cache_id: str
    responses: np.ndarray
    metadata: dict
    cache_hit: bool


def _compute(geometry, positions, config, pra):
    if pra is None:
        raw = [free_field_rir(p, geometry.microphones, config.sample_rate, config.sound_speed)
               for p in positions]
    else:
        room = pra.ShoeBox(geometry.zones.dimensions, fs=config.sample_rate,
                           materials=pra.Material(config.absorption), max_order=config.max_order,
                           use_rand_ism=False, min_phase=False)
        room.set_sound_speed(config.sound_speed)
        room.add_microphone_array(np.asarray(geometry.microphones).T)
        for position in positions:
            room.add_source(position)
        room.compute_rir()
        delay = pra.constants.get("frac_delay_length") // 2
        # Remove the backend's common filter latency. Preserve propagation delay.
        raw = [[response[delay:] for response in channel] for channel in zip(*room.rir)]
    length = max(len(response) for source in raw for response in source)
    return np.asarray([[np.pad(response, (0, length - len(response))) for response in source]
                       for source in raw], dtype="<f8")


def _digest(responses):
    return hashlib.sha256(responses.tobytes()).hexdigest()


def _valid(responses, positions):
    return (
        responses.ndim == 3 and responses.shape[:2] == (len(positions), len(MIC_IDS))
        and responses.shape[-1] > 0 and responses.dtype == np.dtype("<f8")
        and np.isfinite(responses).all() and np.all(np.any(responses != 0, axis=-1))
    )


def cabin_rir(geometry, positions, config=RIRConfig(), cache_root=None):
    config.validate()
    positions = tuple(geometry.zones.check_point(position) for position in positions)
    if not positions or len(set(positions)) != len(positions) or set(positions).intersection(geometry.microphones):
        raise ValueError("Expected distinct noncoincident source positions")
    pra = None
    backend = {"version": "linear-fractional-v1"}
    if config.backend == "shoebox":
        import pyroomacoustics as pra
        backend = {
            "version": pra.__version__,
            "frac_delay_length": pra.constants.get("frac_delay_length"),
            "sinc_lut_granularity": pra.constants.get("sinc_lut_granularity"),
        }
    key = {
        "protocol": "cabin-rir-v1", "config": asdict(config), "backend": backend,
        "room_id": geometry.room_id, "dimensions": geometry.zones.dimensions,
        "microphones": geometry.microphones, "channel_ids": MIC_IDS, "positions": positions,
        "time_origin": "emission", "rt60_estimate_s": None,
    }
    descriptor = json.dumps(key, sort_keys=True, separators=(",", ":"), allow_nan=False)
    cache_id = hashlib.sha256(descriptor.encode()).hexdigest()

    def generate():
        responses = _compute(geometry, positions, config, pra)
        if not _valid(responses, positions):
            raise ValueError("Invalid simulated RIR")
        return responses

    if cache_root is None:
        return RIRResult(cache_id, generate(), key, False)

    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{cache_id}.npz"
    with (root / f"{cache_id}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as stored:
                    responses = stored["responses"]
                    if (stored["descriptor"].item() == descriptor and _valid(responses, positions)
                            and stored["sha256"].item() == _digest(responses)):
                        return RIRResult(cache_id, responses, key, True)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                pass
        responses = generate()
        with tempfile.TemporaryDirectory(dir=root, prefix=".rir-") as staging:
            temporary = Path(staging) / path.name
            np.savez(temporary, responses=responses, descriptor=descriptor, sha256=_digest(responses))
            os.replace(temporary, path)
    return RIRResult(cache_id, responses, key, False)
