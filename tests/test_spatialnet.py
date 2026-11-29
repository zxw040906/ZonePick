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
