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


def test_periodic_checkpoint_resume_matches_uninterrupted(tmp_path, monkeypatch):
    from zonepick.training import train as training

    class Dataset(torch.utils.data.Dataset):
        config = dict(dataset_version="test-v2", split_hash="b" * 64, code_commit="a" * 40,
                      evaluation_protocol="physical-M0-reverberant-v1",
                      counts={"train": 4, "val": 4, "test": 0}, development_validation=True)

        def __init__(self, *_args, **_kwargs):
            self.epoch = 0

        def __len__(self):
            return 4

        def __getitem__(self, index):
            return (torch.randn(8, 64, generator=torch.Generator().manual_seed(index)).numpy(),
                    torch.randn(4, 64, generator=torch.Generator().manual_seed(index + 4)).numpy())

    class Model(torch.nn.Sequential):
        def __init__(self):
            super().__init__(torch.nn.Conv1d(8, 4, 1), torch.nn.Dropout(0.1))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(training, "FourZoneDataset", Dataset)
    monkeypatch.setattr(training, "build_model", lambda **kwargs: Model())
    monkeypatch.setattr(training.subprocess, "check_output", lambda *args, **kwargs: "a" * 40)
    options = dict(model_name="spatialnet_small", validation_interval=1, workers=0, keep_recent=1)
    whole = training.train("unused", steps=3, **options)
    first = training.train("unused", steps=1, validate_initial=True, **options)
    resumed = training.train("unused", steps=2, resume=first["checkpoint"], **options)
    _, initial = training.load_model(first["checkpoint"])
    _, direct = training.load_model(whole["checkpoint"])
    _, continued = training.load_model(resumed["checkpoint"])
    assert (initial["epoch"], initial["consumed"], initial["scheduler"]["_last_lr"]) == (0, 2, [0.001])
    assert (continued["epoch"], continued["consumed"], continued["step"]) == (1, 2, 3)
    assert continued["scheduler"]["_last_lr"] == pytest.approx([0.00099])
    assert torch.equal(direct["torch_rng"], continued["torch_rng"])
    assert direct["python_rng"] == continued["python_rng"]
    assert direct["numpy_rng"][0] == continued["numpy_rng"][0]
    assert (direct["numpy_rng"][1] == continued["numpy_rng"][1]).all()
    assert direct["numpy_rng"][2:] == continued["numpy_rng"][2:]
    assert direct["optimizer"]["param_groups"] == continued["optimizer"]["param_groups"]
    for key, state in direct["optimizer"]["state"].items():
        assert all(torch.equal(value, continued["optimizer"]["state"][key][name])
                   for name, value in state.items())
    assert all(torch.equal(value, continued["model"][key]) for key, value in direct["model"].items())
    assert (tmp_path / first["checkpoint"]).with_name("step-1.pt").is_file()

    bounded = training.train("unused", steps=10, epochs=2, resume=resumed["checkpoint"],
                             keep_every=2, **dict(options, validation_interval=2))
    assert bounded["start_step"] == 3 and bounded["end_step"] == 4
    _, boundary = training.load_model(bounded["checkpoint"])
    assert (boundary["epoch"], boundary["consumed"]) == (2, 0)
    assert (tmp_path / bounded["checkpoint"]).with_name("keep-4.pt").is_file()
    with pytest.raises(ValueError, match="已达到累计 Epoch 上限"):
        training.train("unused", steps=10, epochs=2, resume=bounded["checkpoint"], **options)

    # 模拟安全停止请求在一次更新完成后到达。
    stopped = False
    original_update = training.Progress.update

    def update(progress, **kwargs):
        nonlocal stopped
        original_update(progress, **kwargs)
        if kwargs.get("step") == 1:
            stopped = True

    from contextlib import nullcontext
    monkeypatch.setattr(training, "_stop_request", lambda _: nullcontext(lambda: stopped))
    monkeypatch.setattr(training.Progress, "update", update)
    interrupted = training.train("unused", steps=3, **dict(options, validation_interval=100))
    assert interrupted["end_step"] == 1
    assert interrupted["stop_reason"] == "signal"
    _, interrupted_state = training.load_model(interrupted["checkpoint"])
    assert interrupted_state["consumed"] == 2
    assert interrupted_state["scheduler"]["_last_lr"] == [0.001]


def test_cnn_default_schedule_and_checkpoint(tmp_path, monkeypatch):
    import json

    h5py = pytest.importorskip("h5py")
    from zonepick.training import train as training

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "dataset"
    config = dict(dataset_version="cnn-test", split_hash="d" * 64, samples=64, code_commit="c" * 40,
                  evaluation_protocol="physical-M0-reverberant-v1",
                  counts={"train": 2, "val": 2, "test": 0}, development_validation=True)
    for split in ("train", "val"):
        (root / split).mkdir(parents=True)
        with h5py.File(root / split / "shard.h5", "w") as shard:
            shard["mixture"] = torch.randn(2, 10, 64).numpy()
            shard["reference"] = torch.randn(2, 4, 64).numpy()
    (root / "dataset_info.json").write_text(json.dumps({"config": config}))
    monkeypatch.setattr(training.subprocess, "check_output", lambda *args, **kwargs: "a" * 40)
    report = training.train(root, steps=2, batch_size=1)
    _, state = training.load_model(report["checkpoint"])
    assert state["scheduler"]["_last_lr"] == pytest.approx([0.001 * 0.995 ** 2])
    assert state["epoch"] == 1
    assert not (tmp_path / report["checkpoint"]).with_name("step-1.pt").exists()
