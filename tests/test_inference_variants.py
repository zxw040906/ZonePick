from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from zonepick.datasets.generate import dump
from zonepick.workbench.inference_variants import Variants, options


def test_complete_model_rejects_inline_processing():
    for fields in ({"output_mode": "raw"}, {"calibrated": True}, {"calibration_id": "gain"}):
        with pytest.raises(ValueError, match="登记独立推理方案"):
            options(None, "experiment", fields)
    assert options(None, "experiment", {}) == {"output_mode": "deployment"}


def test_registered_variant_pins_source_and_processing(tmp_path: Path):
    jobs = SimpleNamespace(root=tmp_path, research=lambda: {"experiment": {"status": "completed"}})
    registry = Variants(jobs)
    source = dict(stage="stage", role="latest", checkpoint="run.latest", sha256="checkpoint-sha")
    plan = dict(identity={"model": {"name": "spatialnet_small"}}, step=1000, group_id="group",
                training_calibration={"gains": [1, 2, 3, 4]})
    request = dict(id="experiment", model=source | {"output_mode": "raw"})
    with patch("zonepick.workbench.evaluations.build_plan", return_value=plan):
        record = registry.register(request)
        assert registry.register(request) == record
    assert record["operation"] == "ablate"
    assert record["processing"] == {}
    assert registry.list("experiment") == [record]
    model = source | {"variant_id": record["id"]}
    assert options(jobs, "experiment", model) == {"output_mode": "raw", "calibration_id": None}
    with pytest.raises(ValueError, match="不一致"):
        options(jobs, "experiment", model | {"sha256": "different"})
    dump(registry.root / (record["id"] + ".json"), record | {"output_mode": "deployment"})
    with pytest.raises(ValueError, match="内容已变化"):
        options(jobs, "experiment", model)
