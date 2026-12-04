from dataclasses import asdict

import pytest

from zonepick.evaluation.metrics import amplitude_scores
from zonepick.training.config import TrainingConfig
from zonepick.workbench.groups import Groups
from zonepick.workbench.model_library import assessment, checked_sha


def test_weight_verification_detects_replacement(tmp_path):
    path = tmp_path / "weight.pt"
    path.write_bytes(b"first")
    first = checked_sha(path)
    alias = tmp_path / "latest.pt"
    alias.hardlink_to(path)
    assert checked_sha(alias) == first
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"other")
    replacement.replace(path)
    assert checked_sha(path) != first
    assert checked_sha(alias) == first
    path.unlink()
    assert checked_sha(path) is None


def test_formal_metric_condition_requires_identical_sample_keys():
    class Archive:
        def rows(self, record, model):
            return record["rows"]

    identity = dict(model={"name": "spatialnet_small"}, stage="stage", weight_sha256="a",
                    scene_ids=["val-000000", "val-000001"], split="val", reference="M0",
                    channel_ids=["M0"], protocol="frozen", split_hash="hash")
    record = dict(identity=identity, parts={"spatialnet_small": {}}, evaluation_id="EVAL-1",
                  revision=1, run_id="test")
    record["parts"]["spatialnet_small"] = {"timing": {"processor": "unknown"}, "rtf": {}}
    record["rows"] = [dict(scene_id="val-000000", zone="FL", failure=None, si_sdri_db=2)]
    score = assessment(Archive(), record)["metrics"]["si_sdri_db"]
    identity.update(stage="another", weight_sha256="b")
    record["rows"][0]["si_sdri_db"] = 3
    assert assessment(Archive(), record)["metrics"]["si_sdri_db"]["condition"] == score["condition"]
    record["rows"][0]["zone"] = "FR"
    assert assessment(Archive(), record)["metrics"]["si_sdri_db"]["condition"] != score["condition"]
    assert "output_snr_db" not in assessment(Archive(), record)["metrics"]


def test_group_difference_reports_actual_values():
    cfg = asdict(TrainingConfig("small_v2", lr=0.0001, validation_samples=128))
    records = {"G-1": dict(experiment_id="EXP", archived=False, config=cfg)}
    groups = object.__new__(Groups)
    with pytest.raises(ValueError, match=r"学习率.*0.0001.*0.001.*固定验证场景数.*128.*100"):
        groups.validate_start(records, "G-1", "EXP", cfg | {"lr": 0.001, "validation_samples": 100})


def test_loss_defaults_and_custom_parameter_constraints():
    torch = pytest.importorskip("torch")
    from zonepick.training.components import combined_loss
    from zonepick.training.spatialnet import fixed_zone_loss

    torch.manual_seed(7)
    target = torch.randn(2, 4, 64)
    target[:, -1] = 0
    prediction = torch.randn_like(target)
    default_terms = [
        {"id": "negative_si_sdr", "region": "active", "weight": 1},
        {"id": "l1", "region": "all", "weight": 0.1},
        {"id": "empty_power", "region": "empty", "weight": 1},
    ]
    value, _ = combined_loss(prediction, target, default_terms)
    torch.testing.assert_close(value, fixed_zone_loss(prediction, target))
    with pytest.raises(ValueError, match="卷积分组"):
        TrainingConfig.parse(dict(dataset="small_v2", model_name="spatialnet_small",
                                  spatial_parameters={"dim_ffn": 15}))
    with pytest.raises(ValueError, match="大于零"):
        TrainingConfig.parse(dict(dataset="small_v2", loss=[dict(id="l1", region="all", weight=0)]))


def test_amplitude_metrics_use_output_and_leave_silence_inapplicable():
    import numpy as np

    signal = np.linspace(-0.1, 0.1, 32)
    fields = ["rms_ratio", "projection_error", "polarity_reversed", "output_snr_db", "sd_sdr_db"]
    inverted = amplitude_scores(fields, signal, -2 * signal)
    assert inverted["rms_ratio"] == pytest.approx(2)
    assert inverted["projection_error"] == pytest.approx(3)
    assert inverted["polarity_reversed"] == 1
    assert inverted["output_snr_db"] == pytest.approx(-9.542425, abs=1e-5)
    assert set(amplitude_scores(fields, signal * 0, signal)[key + "_status"] for key in fields) == {"not_applicable"}


def test_explicit_pin_registers_a_cleanup_reference(tmp_path, monkeypatch):
    from zonepick.web.workbench import Workbench

    run_id = "train-run"
    identifier = f"{run_id}.step-20.pt"
    path = tmp_path / "checkpoints" / run_id / "step-20.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weight")
    sha = checked_sha(path)
    wb = Workbench(tmp_path, tmp_path / "runs", lambda: {})
    monkeypatch.setattr(wb, "checkpoints", lambda **_: [dict(id=identifier, sha256=sha)])
    assert wb.results.pin_model(dict(id=identifier, sha256=sha, pinned=True))["pinned"]
    assert wb.results.reference_details()[identifier] == {"用户固定"}
    inventory = wb.results.historical_checkpoints()
    assert next(row for row in inventory if row["id"] == identifier)["protected"]
    assert not wb.results.pin_model(dict(id=identifier, sha256=sha, pinned=False))["pinned"]
    assert path.read_bytes() == b"weight"
