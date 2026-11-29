import numpy as np

from zonepick.simulation.cabin_rir import RIRConfig, cabin_rir
from zonepick.simulation.car_geometry import load_car_geometry


def test_rir_cache_changes_with_parameters_and_recovers_damage(tmp_path):
    geometry = load_car_geometry()
    config = RIRConfig(backend="free_field")
    first = cabin_rir(geometry, geometry.seats, config, tmp_path)
    repeated = cabin_rir(geometry, geometry.seats, config, tmp_path)
    expected = np.linalg.norm(np.asarray(geometry.seats)[:, None] - geometry.microphones,
                              axis=-1) * config.sample_rate / config.sound_speed
    assert np.max(np.abs(np.abs(first.responses).argmax(axis=-1) - expected)) <= 0.5
    assert first.responses.shape[:2] == (4, 10)
    assert not first.cache_hit and repeated.cache_hit
    np.testing.assert_array_equal(first.responses, repeated.responses)
    changed = cabin_rir(geometry, geometry.seats, RIRConfig(backend="free_field", sound_speed=330), tmp_path)
    assert changed.cache_id != first.cache_id and not changed.cache_hit
    (tmp_path / f"{first.cache_id}.npz").write_bytes(b"bad archive")
    recovered = cabin_rir(geometry, geometry.seats, config, tmp_path)
    assert not recovered.cache_hit
    np.testing.assert_array_equal(first.responses, recovered.responses)
