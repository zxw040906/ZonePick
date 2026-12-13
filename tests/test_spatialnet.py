import pytest

torch = pytest.importorskip("torch")

from zonepick.training.spatialnet import SpatialNetSmall, fixed_zone_loss


def test_spatialnet_cpu_short_forward_backward():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = SpatialNetSmall()
        assert sum(p.numel() for p in model.parameters()) == 1_589_688
        x = torch.randn(1, 8, 801)
        assert torch.allclose(model.synthesis(model.analysis(x), 801), x, atol=1e-6)
        y = model(x)
        assert tuple(y.shape) == (1, 4, 801)
        targets = torch.zeros_like(y)
        targets[:, 2] = torch.randn_like(targets[:, 2])
        loss = fixed_zone_loss(y, targets)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        silence = fixed_zone_loss(torch.ones_like(y), torch.zeros_like(y))
        assert abs(float(silence)-1.1) < 1e-6
    finally:
        torch.set_num_threads(threads)


def test_native_six_mic_encoder_and_shared_initialization():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        eight = SpatialNetSmall(8)
        torch.manual_seed(42)
        six = SpatialNetSmall(6)
    assert six.network.encoder.weight.shape == (96, 12, 5)
    assert sum(p.numel() for p in six.parameters()) == 1_587_768
    six_state = six.state_dict()
    for name, parameter in eight.state_dict().items():
        if not name.startswith("network.encoder."):
            assert torch.equal(parameter, six_state[name])
    with pytest.raises(ValueError, match="Expected"):
        six(torch.zeros(1, 8, 512))
    with pytest.raises(RuntimeError, match="size mismatch"):
        six.load_state_dict(eight.state_dict())
