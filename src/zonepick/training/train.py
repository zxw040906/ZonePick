"""Bounded, resumable fixed-zone baseline training."""
import hashlib
from pathlib import Path
import random
import subprocess
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from zonepick.datasets.generate import create_run
from zonepick.training.dataset import FourZoneDataset
from zonepick.training.model import NeuralBaseline


def _loss(estimate, reference, name):
    if name == "l1":
        return torch.nn.functional.l1_loss(estimate.float(), reference)
    return torch.nn.functional.mse_loss(estimate.float(), reference)


def load_model(checkpoint, device="cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = NeuralBaseline(**state["model_config"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def train(dataset, *, mic_count=8, steps=12, batch_size=2, workers=0, width=16,
          seed=42, device="cpu", amp=False, resume=None, loss_name="l1", validation_batches=4, lr=0.001):
    if min(steps, batch_size, width, validation_batches) < 1 or workers < 0 or lr <= 0:
        raise ValueError("Expected positive training options")
    device = torch.device(device)
    if amp and device.type != "cuda":
        raise ValueError("AMP is available for CUDA validation")
    if loss_name not in {"l1", "mse"}:
        raise ValueError("Unsupported reconstruction loss")
    train_set = FourZoneDataset(dataset, "train", mic_count)
    val_set = FourZoneDataset(dataset, "val", mic_count)
    config = train_set.config
    train_config = dict(mic_count=mic_count, width=width)
    compatibility = dict(dataset_version=config["dataset_version"], split_hash=config["split_hash"],
                         batch_size=batch_size, seed=seed, amp=amp, lr=lr, loss=loss_name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = NeuralBaseline(**train_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    step, epoch, consumed, best = 0, 0, 0, float("inf")
    if resume:
        _, state = load_model(resume)
        if state["compatibility"] != compatibility or state["model_config"] != train_config:
            raise ValueError("Checkpoint and current training configuration differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, epoch, consumed, best = (state[key] for key in ("step", "epoch", "consumed", "best"))
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    start_step = step
    run_key = f"baseline-{uuid4().hex}"
    checkpoint_dir = Path("checkpoints") / run_key
    checkpoint_dir.mkdir(parents=True)
    history = []
    validation = DataLoader(val_set, batch_size=batch_size, num_workers=workers, shuffle=False)

    def state_dict():
        return dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), step=step, epoch=epoch,
                    consumed=consumed, best=best, model_config=train_config, compatibility=compatibility,
                    torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)

    started = perf_counter()
    with SummaryWriter(str(Path("runs") / run_key / "tensorboard")) as writer:
        while step < start_step + steps:
            model.train()
            generator = torch.Generator().manual_seed(seed + epoch)
            order = torch.randperm(len(train_set), generator=generator).tolist()
            loader = DataLoader(train_set, batch_size=batch_size, sampler=order[consumed:],
                                num_workers=workers, generator=generator)
            for mixture, target in loader:
                optimizer.zero_grad(set_to_none=True)
                mixture, target = mixture.to(device), target.to(device)
                with torch.autocast("cuda", enabled=amp):
                    loss = _loss(model(mixture), target, loss_name)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                step += 1
                consumed += len(mixture)
                value = loss.item()
                writer.add_scalar("loss/train", value, step)
                history.append(dict(step=step, split="train", loss=value))
                if step == start_step + steps:
                    break
            if consumed == len(train_set):
                epoch, consumed = epoch + 1, 0
            model.eval()
            total, examples = 0.0, 0
            with torch.inference_mode():
                from itertools import islice
                for mixture, target in islice(validation, validation_batches):
                    loss = _loss(model(mixture.to(device)), target.to(device), loss_name)
                    total += loss.item() * len(mixture)
                    examples += len(mixture)
            value = total / examples
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite validation loss")
            writer.add_scalar("loss/val", value, step)
            history.append(dict(step=step, split="val", loss=value))
            if value < best:
                best = value
                torch.save(state_dict(), checkpoint_dir / f"best-{step}.pt")
            latest = checkpoint_dir / f"step-{step}.pt"
            torch.save(state_dict(), latest)
    loaded, state = load_model(latest, device)
    with torch.inference_mode():
        probe = torch.from_numpy(val_set[0][0][None]).to(device)
        if not torch.equal(loaded(probe), model(probe)) or state["step"] != step:
            raise RuntimeError("Reloaded checkpoint disagrees with training state")
    sha = hashlib.sha256(latest.read_bytes()).hexdigest()
    resolved = dict(config, seed=seed, dataset_code_commit=config["code_commit"],
                    code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    evaluation_protocol="neural-training-validation-v1", reference=config["evaluation_protocol"],
                    train=compatibility, architecture=train_config, start_step=start_step,
                    validation_batches=validation_batches, workers=workers, requested_steps=steps)
    environment = {"torch": str(torch.__version__), "device": str(device).replace(":", "-")}
    if device.type == "cuda":
        environment.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device).replace(" ", "_"))
    stats = dict(start_step=start_step, end_step=step, elapsed_s=perf_counter() - started,
                 checkpoint_reloaded=True, best_val_loss=best, last_val_loss=value,
                 train_steps=steps, parameters=sum(parameter.numel() for parameter in model.parameters()),
                 device_memory_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    if resume:
        stats["resume_checkpoint_id"] = f"{Path(resume).parent.name}.{Path(resume).name}"
        stats["resume_checkpoint_sha256"] = hashlib.sha256(Path(resume).read_bytes()).hexdigest()
    checkpoint = {"id": f"{run_key}.{latest.name}", "sha256": sha}
    publication = create_run(resolved, "training", {"neural_baseline_v0": {}}, statistics=stats,
                             environment=environment, model={"name": "neural_baseline_v0", **train_config},
                             checkpoint=checkpoint, steps=step, tables={"training_history.csv": history},
                             mic_counts=(mic_count,))
    return {"run": str(publication), "checkpoint": str(latest), **stats}
