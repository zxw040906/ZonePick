import numpy as np
import pytest

from zonepick.evaluation.metrics import amplitude_diagnostics


def test_signed_amplitude_diagnostics_and_silence():
    target = np.array([-1.0, 1.0, -2.0, 2.0])
    result = amplitude_diagnostics(-3 * target + 1, target)
    assert result["signed_gain"] == pytest.approx(-3)
    assert result["rms_ratio"] == pytest.approx(3)
    assert result["gain_error_db"] == pytest.approx(20 * np.log10(3))
    assert result["snr_db"] == pytest.approx(-10 * np.log10(16))
    assert result["sd_sdr_db"] == pytest.approx(10 * np.log10(9 / 16))
    assert result["polarity_reversed"] is True
    assert result["peak"] == 7 and result["clip_fraction"] == 0.5
    silent = amplitude_diagnostics(target, np.zeros_like(target), active=False)
    assert silent["valid_target"] is False and silent["signed_gain"] is None
    assert silent["empty_power"] == pytest.approx(2.5)


def test_spatialnet_l1_parameter_preserves_original_and_gradients():
    torch = pytest.importorskip("torch")
    from zonepick.training.spatialnet import fixed_zone_loss, fixed_zone_loss_components

    output = torch.linspace(-1, 1, 32).reshape(1, 4, 8).requires_grad_()
    reference = torch.randn(output.shape, generator=torch.Generator().manual_seed(7))
    default = fixed_zone_loss(output, reference)
    assert torch.equal(default, fixed_zone_loss(output, reference, 0.1))
    alternate, components = fixed_zone_loss_components(output, reference, 0.5)
    assert float((alternate - default).detach()) == pytest.approx(
        float(0.4 * components["reconstruction_l1"].detach()), abs=2e-6)
    alternate.backward()
    assert torch.isfinite(output.grad).all()
