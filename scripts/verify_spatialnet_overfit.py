"""用一个固定 Pilot 训练场景检查四区梯度及记忆能力。"""
import argparse
import csv
import json
import random
from time import perf_counter

import numpy as np
import torch

from zonepick.training.dataset import FourZoneDataset
from zonepick.training.spatialnet import SpatialNetSmall, fixed_zone_loss
from zonepick.training.train import _zone_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("output", type=argparse.FileType("x"))
    parser.add_argument("--steps", type=int, choices=range(1, 51), default=30)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("诊断要求一张可见的 BF16 CUDA GPU")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    dataset = FourZoneDataset(args.dataset, "train", 8, samples=64000)
    for index in range(len(dataset)):
        mixture, target = dataset[index]
        active = (target - target.mean(axis=-1, keepdims=True)).var(axis=-1) > 1e-10
        if active.sum() == 2:
            break
    else:
        raise RuntimeError("未找到固定两活跃区诊断样本")
    mixture = torch.from_numpy(mixture[None]).to(device)
    target = torch.from_numpy(target[None]).to(device)
    model = SpatialNetSmall().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print(json.dumps(dict(index=index, active=active.tolist(), samples=64000, steps=args.steps)), flush=True)
    started = perf_counter()
    writer = None
    with args.output as stream:
        for step in range(args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(step < args.steps), torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(mixture)
            if output.shape != target.shape or not torch.isfinite(output).all():
                raise RuntimeError("四区输出不符合维度或有限性约束")
            loss = fixed_zone_loss(output, target)
            metrics = _zone_metrics(output.detach(), target, mixture[:, :1])
            row = dict(step=step, split="train", loss=loss.item(),
                       **{name: amount / count if count else None for name, (amount, count) in metrics.items()})
            norm = None
            if step < args.steps:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True).item()
                optimizer.step()
            row.update(gradient_norm=norm, elapsed_s=perf_counter() - started,
                       device_memory_peak_bytes=torch.cuda.max_memory_allocated(device))
            if writer is None:
                writer = csv.DictWriter(stream, row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
