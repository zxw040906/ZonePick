"""Picklable HDF5 dataset with per-read worker-owned file handles."""
from bisect import bisect_right
import json
from pathlib import Path

import h5py
from torch.utils.data import Dataset

from zonepick.simulation.car_geometry import load_car_geometry


class FourZoneDataset(Dataset):
    def __init__(self, directory, split, mic_count):
        root = Path(directory)
        self.config = json.loads((root / "dataset_info.json").read_text())["config"]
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
            mixture = self.layout.select(store["mixture"][local])
            reference = store["reference"][local]
        return mixture, reference
