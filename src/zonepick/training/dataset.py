"""可序列化的 HDF5 数据集。每次读取时由当前进程独立打开文件。"""
from bisect import bisect_right
from collections import defaultdict, deque
import json
from pathlib import Path

import h5py
import numpy as np
from torch.utils.data import Dataset

from zonepick.simulation.car_geometry import load_car_geometry


class FourZoneDataset(Dataset):
    def __init__(self, directory, split, mic_count, *, samples=None, seed=42, include_activity=False):
        root = Path(directory)
        self.config = json.loads((root / "dataset_info.json").read_text())["config"]
        self.samples, self.seed, self.epoch = samples, seed, 0
        self.split, self.include_activity = split, include_activity
        if samples is not None and not 0 < samples <= self.config["samples"]:
            raise ValueError("Crop does not fit in the dataset window")
        self.files = sorted((root / split).glob("*.h5"))
        self.layout = load_car_geometry().layout(mic_count)
        self.offsets = [0]
        for path in self.files:
            with h5py.File(path) as shard:
                self.offsets.append(self.offsets[-1] + len(shard["mixture"]))
        if not self.files or self.offsets[-1] != self.config["counts"][split]:
            raise ValueError(f"Incomplete dataset split: {split}")

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect_right(self.offsets, index) - 1
        local = index - self.offsets[shard]
        with h5py.File(self.files[shard]) as store:
            length = store["mixture"].shape[-1]
            size = self.samples or length
            frame_samples = self.config.get("acoustics", {}).get("activity_frame_samples", 1)
            last_start_frame = (length - size) // frame_samples
            start_frame = last_start_frame // 2
            if self.split == "train":
                # 裁剪位置由轮次和样本编号决定，避免读取进程的调度顺序影响结果。
                seed = np.random.SeedSequence([self.seed, self.epoch, index])
                rng = np.random.default_rng(seed)
                start_frame = int(rng.integers(last_start_frame + 1))
            start_sample = start_frame * frame_samples
            stop_sample = start_sample + size
            span = slice(start_sample, stop_sample)
            mixture = self.layout.select(store["mixture"][local, :, span])
            reference = store["reference"][local, :, span]
            if self.include_activity:
                if "activity" not in store:
                    raise ValueError("Stored activity is unavailable on this dataset")
                # 结束帧向上取整，纳入只被裁剪窗口覆盖一部分的最后一帧。
                stop_frame = (stop_sample + frame_samples - 1) // frame_samples
                activity = store["activity"][local, :, start_frame:stop_frame]
                return mixture, reference, activity
        return mixture, reference

    def validation_indices(self, count):
        """按人数、语种、目标 SNR 和占用区分层，从各组轮流选取场景。"""
        groups = defaultdict(deque)
        for offset, path in zip(self.offsets, self.files):
            with h5py.File(path) as store:
                for local, raw in enumerate(store["metadata"]):
                    meta = json.loads(raw)
                    snr = meta.get("target_snr_db")
                    key = (len(meta.get("sources", [])), str(meta.get("language", "")),
                           round(snr / 5) if snr is not None else float("inf"),
                           tuple(meta.get("occupied", [])))
                    groups[key].append(offset + local)
        rng = np.random.default_rng(self.seed)
        for group in groups.values():
            shuffled = rng.permutation(list(group))
            group.clear()
            group.extend(shuffled.tolist())
        pending_order = [groups[key] for key in sorted(groups)]
        rng.shuffle(pending_order)
        pending = deque(pending_order)
        selected = []
        while len(selected) < count:
            group = pending.popleft()
            selected.append(group.popleft())
            if group:
                pending.append(group)
        return selected
