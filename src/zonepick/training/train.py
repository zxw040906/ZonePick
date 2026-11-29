"""Bounded, resumable fixed-zone baseline training."""
from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from zonepick.datasets.generate import create_run
from zonepick.training.dataset import FourZoneDataset
from zonepick.training.model import build_model
from zonepick.training.progress import Progress


def _loss(estimate, reference, name):
    if name == "zone_si_sdr":
        from zonepick.training.spatialnet import fixed_zone_loss
        return fixed_zone_loss(estimate, reference)
    if name == "l1":
        return torch.nn.functional.l1_loss(estimate.float(), reference)
    return torch.nn.functional.mse_loss(estimate.float(), reference)


def load_model(checkpoint, device="cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(**state["model_config"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state


def train(dataset, *, mic_count=8, steps=12, batch_size=2, workers=0, width=16,
          seed=42, device="cpu", amp=False, resume=None, loss_name="l1", validation_batches=4, lr=0.001,
          model_name="neural_baseline_v0", crop_seconds=None):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(device)
    if model_name == "spatialnet_small" and (world > 1 or (device.type == "cuda" and
            (device.index not in (None, 0) or torch.cuda.device_count() != 1))):
        raise ValueError("SpatialNet requires one explicitly visible CUDA device or CPU")
    if world > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        return _train(dataset, mic_count, steps, batch_size, workers, width, seed, device,
                      amp, resume, loss_name, validation_batches, lr, model_name, crop_seconds)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _train(dataset, mic_count, steps, batch_size, workers, width, seed, device,
           amp, resume, loss_name, validation_batches, lr, model_name, crop_seconds):
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if world > 1 and resume:
        raise ValueError("DDP checkpoint resume is not yet supported")
    if min(steps, batch_size, width, validation_batches) < 1 or workers < 0 or lr <= 0:
        raise ValueError("Expected positive training options")
    if amp and device.type != "cuda":
        raise ValueError("AMP is available for CUDA validation")
    spatial = model_name == "spatialnet_small"
    if spatial:
        loss_name = "zone_si_sdr"
        crop_seconds = 4 if crop_seconds is None else crop_seconds
    if loss_name not in {"l1", "mse", "zone_si_sdr"}:
        raise ValueError("Unsupported reconstruction loss")
    crop = round(crop_seconds * 16000) if crop_seconds is not None else None
    train_set = FourZoneDataset(dataset, "train", mic_count, samples=crop, seed=seed)
    val_set = FourZoneDataset(dataset, "val", mic_count, samples=crop, seed=seed)
    config = train_set.config
    train_config = (dict(name=model_name, mic_count=mic_count) if spatial
                    else dict(mic_count=mic_count, width=width))
    compatibility = dict(dataset_version=config["dataset_version"], split_hash=config["split_hash"],
                         batch_size=batch_size, seed=seed, amp=amp, lr=lr, loss=loss_name)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if spatial or crop is not None:
        compatibility["crop_samples"] = crop
    model = build_model(**train_config).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    network = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
               if world > 1 else model)
    optimizer = (torch.optim.Adam if spatial else torch.optim.AdamW)(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99 if spatial else 0.995)
    bf16 = spatial and amp and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=amp and not bf16)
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
    if rank == 0:
        checkpoint_dir.mkdir(parents=True)
    history = []
    validation_indices = range(min(len(val_set), validation_batches * batch_size))
    validation = DataLoader(val_set, batch_size=batch_size, num_workers=workers,
                            sampler=list(validation_indices)[rank::world])
    training_sampler = DistributedSampler(train_set, num_replicas=world, rank=rank, seed=seed) if world > 1 else None

    def totals(value, count):
        if world > 1:
            pair = torch.tensor([value, count], dtype=torch.float64, device=device)
            dist.all_reduce(pair)
            return pair.tolist()
        return value, count

    def state_dict():
        return dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), step=step, epoch=epoch,
                    consumed=consumed, best=best, model_config=train_config, compatibility=compatibility,
                    torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)

    started = perf_counter()
    progress = Progress(run_key, dataset=config["dataset_version"], device=device, mic_count=mic_count,
                        initial=start_step, total=start_step + steps) if rank == 0 else None
    logging = SummaryWriter(str(Path("runs") / run_key / "tensorboard")) if rank == 0 else nullcontext()
    with logging as writer:
        while step < start_step + steps:
            network.train()
            train_set.epoch = epoch
            generator = torch.Generator().manual_seed(seed + epoch)
            if training_sampler:
                training_sampler.set_epoch(epoch)
                order = list(training_sampler)
            else:
                order = torch.randperm(len(train_set), generator=generator).tolist()
            loader = DataLoader(train_set, batch_size=batch_size, sampler=order[consumed:],
                                num_workers=workers, generator=generator)
            for mixture, target in loader:
                optimizer.zero_grad(set_to_none=True)
                mixture, target = mixture.to(device), target.to(device)
                with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16 if bf16 else torch.float16):
                    loss = _loss(network(mixture), target, loss_name)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                if not spatial:
                    scheduler.step()
                step += 1
                consumed += len(mixture)
                total, examples = totals(loss.item() * len(mixture), len(mixture))
                if writer:
                    writer.add_scalar("loss/train", total / examples, step)
                    history.append(dict(step=step, split="train", loss=total / examples))
                    writer.add_scalar("train/lr", scheduler.get_last_lr()[0], step)
                    writer.add_scalar("train/gradient_norm", gradient_norm.item(), step)
                    progress.update(step=step, epoch=epoch, batch=consumed,
                                    loss=total / examples, lr=scheduler.get_last_lr()[0],
                                    gradient_norm=gradient_norm.item())
                if step == start_step + steps:
                    break
            if consumed == len(order):
                epoch, consumed = epoch + 1, 0
                if spatial:
                    scheduler.step()
            model.eval()
            total, examples = 0.0, 0
            with torch.inference_mode():
                for mixture, target in validation:
                    loss = _loss(model(mixture.to(device)), target.to(device), loss_name)
                    total += loss.item() * len(mixture)
                    examples += len(mixture)
            total, examples = totals(total, examples)
            value = total / examples
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite validation loss")
            if not writer:
                continue
            writer.add_scalar("loss/val", value, step)
            history.append(dict(step=step, split="val", loss=value))
            if value < best:
                best = value
                torch.save(state_dict(), checkpoint_dir / f"best-{step}.pt")
            latest = checkpoint_dir / f"step-{step}.pt"
            torch.save(state_dict(), latest)
            progress.update(force=True, validation_loss=value, best_val_loss=best,
                            latest_checkpoint=latest.name, step=step, epoch=epoch)
    if world > 1:
        # DDP synchronizes gradients; verify the trained parameters agree between ranks.
        for parameter in model.parameters():
            reference = parameter.detach().clone()
            dist.broadcast(reference, src=0)
            if not torch.equal(parameter, reference):
                raise RuntimeError("DDP parameters differ across ranks")
    if rank != 0:
        return None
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
                    validation_batches=validation_batches, workers=workers, requested_steps=steps, world_size=world)
    environment = {"torch": str(torch.__version__), "device": str(device).replace(":", "-")}
    if world > 1:
        environment["distributed_backend"] = dist.get_backend()
    if device.type == "cuda":
        environment.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device).replace(" ", "_"))
    stats = dict(start_step=start_step, end_step=step, elapsed_s=perf_counter() - started,
                 checkpoint_reloaded=True, best_val_loss=best, last_val_loss=value,
                 train_steps=steps, world_size=world, ddp_parameters_identical=world > 1,
                 parameters=sum(parameter.numel() for parameter in model.parameters()),
                 device_memory_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    if resume:
        stats["resume_checkpoint_id"] = f"{Path(resume).parent.name}.{Path(resume).name}"
        stats["resume_checkpoint_sha256"] = hashlib.sha256(Path(resume).read_bytes()).hexdigest()
    checkpoint = {"id": f"{run_key}.{latest.name}", "sha256": sha}
    publication = create_run(resolved, "training", {model_name: {}}, statistics=stats,
                             environment=environment, model={"name": model_name, **train_config},
                             checkpoint=checkpoint, steps=step, tables={"training_history.csv": history},
                             mic_counts=(mic_count,))
    progress.update(force=True, status="completed", publication_run=publication.parent.name)
    return {"run": str(publication), "checkpoint": str(latest), **stats}
