import pytest

torch = pytest.importorskip("torch")

from zonepick.training.model import NeuralBaseline


@pytest.mark.parametrize("count", [8, 6, 4, 3, 2])
def test_training_baseline_cpu_gradients(count):
    model = NeuralBaseline(count)
    result = model(torch.randn(2, count, 128))
    assert result.shape == (2, 4, 128)
    loss = result.square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
