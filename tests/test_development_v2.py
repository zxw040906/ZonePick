import numpy as np

from zonepick.datasets.development_v2 import PROTOCOL, _activity, _intervals, mix_sources, sample_geometry
from zonepick.simulation.cabin_rir import RIRConfig, cabin_rir
from zonepick.simulation.car_geometry import geometry_for_scene, load_car_geometry


def test_same_zone_sum_unassigned_and_inactive():
    sources = [np.full((10, 640), value, dtype="float32") for value in (.1, .2, .05)]
    noise = np.zeros((10, 640), dtype="float32")
    mixture, reference = mix_sources(sources[:2], ["FL", "FL"], noise, interference=sources[2:])
    np.testing.assert_allclose(reference[0], sources[0]+sources[1])
    np.testing.assert_array_equal(reference[1:], 0)
    np.testing.assert_allclose(mixture, np.sum(sources, axis=0))
    assert not _activity(reference[1, 0]).any()
    signal = np.r_[np.ones(320), np.zeros(320), np.ones(300)]
    assert _intervals(_activity(signal), len(signal)) == [[0, 320], [640, 940]]


def test_geometry_round_trip_zone_boundary_and_midline_mirror():
    original = load_car_geometry()
    magnitude = original.zones.dividers[0]
    assert original.zones.zone_id([magnitude-.001, 1., 1.]) == "FL"
    assert original.zones.zone_id([magnitude+.001, 1., 1.]) == "FR"
    result = cabin_rir(original, [(magnitude-.3, 1., 1.), (magnitude+.3, 1., 1.)],
                       RIRConfig(backend="free_field"))
    np.testing.assert_allclose(result.responses[0, [8, 9]], result.responses[1, [8, 9]], atol=1e-12)
    actual = sample_geometry(np.random.default_rng(9), PROTOCOL)
    restored = geometry_for_scene({"geometry": actual.to_dict()})
    for count in (2, 3, 4, 6, 8):
        assert actual.layout(count) == restored.layout(count)


def test_development_version_cannot_bypass_frozen_gate(tmp_path):
    import pytest

    from zonepick.datasets.generate import generate

    target = tmp_path / "unpublished"
    with pytest.raises(ValueError, match="development version budget"):
        generate({}, tmp_path, target, "small_v2", [48000, 6000, 6000], 42, 6, 4, 20, "lzf")
    for version in ("benchmark_v1", "pilot_as_formal", "small_v3"):
        with pytest.raises(ValueError, match="approved frozen manifest"):
            generate({}, tmp_path, target, version, [2, 1, 1], 42, 6, 4, 20, "lzf")
    assert not target.exists()
