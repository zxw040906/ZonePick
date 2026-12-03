import csv

import pytest

from zonepick.experiments import MAX_FILE
from zonepick.experiments.history import FIELDS, page, summarize


@pytest.mark.parametrize("steps", [120_000, 360_000])
def test_long_history_preserves_observations(tmp_path, steps):
    path = tmp_path / "training_history.csv"
    start = 12000
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(dict(step=start, split="val", loss=-12.125))
        for step in range(start + 1, start + steps + 1):
            writer.writerow(dict(step=step, split="train", loss=-21.505399703979492,
                                 si_sdr_db=21.524501037597656, lr=0.0007397003733882801,
                                 gradient_norm=15.276880264282227, step_seconds=0.288006620015949))
            if step % 2000 == 0:
                writer.writerow(dict(step=step, split="val", loss=-19.81584170460701))
    assert path.stat().st_size > MAX_FILE
    history, info = summarize(path, start, start + steps, epoch_steps=4000)
    assert info["raw_rows"] == steps + steps // 2000 + 1
    assert len(history) < 1500
    assert sum(row["split"] == "val" for row in history) == info["validation_rows"]
    assert sum(row["window_count"] or 0 for row in history) == steps
    assert all(row["record_kind"] == "observed" for row in history if row["split"] == "val")
    assert {row["step"] for row in history if row["split"] == "train"} == (
        {start + 1} | set(range(start + 4000, start + steps + 1, 4000)))
    selected = page(path, start=start + 40, end=start + 70, offset=10, limit=3)
    assert [record["step"] for record in selected] == [start + 50, start + 51, start + 52]


@pytest.mark.parametrize("contents", [
    "step,split,loss,path\n1,train,2,secret\n",
    "step,split,loss\n1,train,nan\n",
    "step,split,loss\n1,train,1,0\n",
    "step,split,loss\n2,train,1\n2,val,1\n",
])
def test_invalid_raw_history(tmp_path, contents):
    source = tmp_path / "history"
    source.write_text(contents)
    with pytest.raises(ValueError):
        summarize(source, 0, 2)
    alias = tmp_path / "alias"
    alias.symlink_to(source)
    with pytest.raises(OSError):
        page(alias)
    with pytest.raises(FileNotFoundError):
        summarize(tmp_path / "missing", 0, 2)
