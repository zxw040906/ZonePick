"""Picklable HDF5 dataset with per-read worker-owned file handles."""
from bisect import bisect_right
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
            frame = self.config.get("acoustics", {}).get("activity_frame_samples", 1)
            range_ = (length-size)//frame
            offset = (int(np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
                          .integers(range_+1)) if self.split == "train" else range_//2) * frame
            span = slice(offset, offset+size)
            mixture = self.layout.select(store["mixture"][local, :, span])
            reference = store["reference"][local, :, span]
            if self.include_activity:
                if "activity" not in store:
                    raise ValueError("Stored activity is unavailable on this dataset")
                return mixture, reference, store["activity"][local, :, offset//frame:-(-(offset+size)//frame)]
        return mixture, reference
