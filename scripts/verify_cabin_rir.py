"""Measure direct paths, additivity and cache behavior, then seal public metrics."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter
from uuid import uuid4

import numpy as np

from zonepick.experiments import seal_run
from zonepick.simulation.cabin_rir import RIRConfig, cabin_rir
from zonepick.simulation.car_geometry import load_car_geometry
from zonepick.simulation import convolve, mix_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--cache", type=Path, default=Path("data/rir/simulated"))
    args = parser.parse_args()
    import pyroomacoustics

    geometry = load_car_geometry()
    configs = [RIRConfig(backend="free_field", max_order=0), RIRConfig(max_order=0), RIRConfig()]
    expected = np.linalg.norm(np.asarray(geometry.seats)[:, None] - geometry.microphones,
                              axis=-1) * configs[0].sample_rate / configs[0].sound_speed
    statistics = {}
    for config in configs[:2]:
        result = cabin_rir(geometry, geometry.seats, config)
        peaks = np.argmax(np.abs(result.responses), axis=-1)
        error = float(np.max(np.abs(peaks - expected)))
        if error > 1:
            raise RuntimeError("Direct path inconsistent with propagation")
        statistics[f"{config.backend}_max_peak_error_samples"] = error
    with tempfile.TemporaryDirectory(prefix="zonepick-rir-") as temporary:
        start = perf_counter()
        cold = cabin_rir(geometry, geometry.seats, configs[-1], temporary)
        cold_seconds = perf_counter() - start
        start = perf_counter()
        warm = cabin_rir(geometry, geometry.seats, configs[-1], temporary)
        warm_seconds = perf_counter() - start
        if cold.cache_hit or not warm.cache_hit or not np.array_equal(cold.responses, warm.responses):
            raise RuntimeError("Cold and warm cache responses differ")
        (Path(temporary) / f"{cold.cache_id}.npz").write_bytes(b"corrupt")
        rebuilt = cabin_rir(geometry, geometry.seats, configs[-1], temporary)
        if rebuilt.cache_hit or not np.array_equal(cold.responses, rebuilt.responses):
            raise RuntimeError("Corrupt cache recovery differs")
    retained = cabin_rir(geometry, geometry.seats, configs[-1], args.cache)
    signals = np.random.default_rng(0).normal(size=(4, 2048))
    mixture, components = mix_sources(signals, retained.responses, [1] * 4)
    reference = sum(convolve(signal, response) for signal, response in zip(signals, retained.responses))
    additivity = float(np.max(np.abs(mixture - reference)))
    if additivity > 1e-12 or not np.isfinite(components).all():
        raise RuntimeError("RIR convolution is not additive")
    statistics.update(cold_seconds=cold_seconds, warm_seconds=warm_seconds,
                      corrupt_cache_rebuilt=True, convolution_max_absolute_error=additivity,
                      response_shape=list(retained.responses.shape), cache_id=retained.cache_id)
    now = datetime.now(timezone.utc).astimezone()
    run_id = f"cabin-rir-{now:%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"
    output = args.runs / run_id / "publication"
    output.mkdir(parents=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = dict(
        run_id=run_id, date=now.date().isoformat(), code_commit=sha,
        dataset_version="cabin_geometry_v0", split_hash=None,
        evaluation_protocol="cabin-rir-check-v1", mic_counts=[8, 6, 4, 3, 2],
        algorithms={name: {} for name in ("free_field", "shoebox")},
        model={}, checkpoint=None, seed=0,
        environment={"python": platform.python_version(), "numpy": np.__version__,
                     "pyroomacoustics": pyroomacoustics.__version__, "device": "cpu"},
        training_steps=None, splits={}, status="completed", development_validation=True,
    )
    config = dict(rir=[asdict(config) for config in configs], source_coordinates=geometry.seats,
                  dimensions=geometry.zones.dimensions, microphones=geometry.microphones,
                  cache_benchmark="single-read-in-fresh-directory")
    for name, content in (("metadata", metadata), ("config", config), ("statistics", statistics)):
        (output / f"{name}.json").write_text(json.dumps(content, indent=2) + "\n")
    seal_run(output)
    print(output)
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
