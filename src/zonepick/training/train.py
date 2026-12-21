"""在指定步数内训练固定四区基线，并支持从检查点续跑。"""
from datetime import datetime
from zoneinfo import ZoneInfo
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import os
from pathlib import Path
import random
import signal
import subprocess
from threading import current_thread, main_thread
from time import perf_counter
import math

from zonepick.training.config import SPATIALNET_RANDOM_INITIALIZATION, TIMEZONE, run_name, step_budget

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from zonepick.datasets.generate import dump, publication_metadata
from zonepick.experiments.history import FIELDS, HistoryWriter
from zonepick.training.publication import COMPLETION, publish
from zonepick.training.dataset import FourZoneDataset
from zonepick.training.model import build_model
from zonepick.training.progress import Progress


def _loss(estimate, reference, name, l1_weight=0.1):
    if name == "zone_si_sdr":
        from zonepick.training.spatialnet import fixed_zone_loss
        return fixed_zone_loss(estimate, reference, l1_weight)
    if name == "l1":
        return torch.nn.functional.l1_loss(estimate.float(), reference)
    return torch.nn.functional.mse_loss(estimate.float(), reference)


def read_checkpoint(checkpoint, expected_sha256=None):
    with Path(checkpoint).open("rb") as stream:
        if expected_sha256:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != expected_sha256:
                raise ValueError("检查点 SHA-256 不匹配")
            stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=False)


def load_model(checkpoint, device="cpu", *, expected_sha256=None, raw=False):
    state = read_checkpoint(checkpoint, expected_sha256)
    model = build_model(**state["model_config"])
    model.load_state_dict(state["model"])
    if not raw and state.get("training_calibration") is not None:
        from zonepick.calibration import multiply_training, validate_calibration

        profile = state["training_calibration"]
        gain = validate_calibration(profile, profile["binding"])
        model.register_forward_hook(lambda _model, _inputs, output:
                                    multiply_training(output, output.new_tensor(gain, dtype=torch.float32)[None, :, None]))
    return model.to(device).eval(), state


@contextmanager
def _stop_request(enabled):
    requested = False

    def request(_signal, _frame):
        nonlocal requested
        requested = True

    previous = {}
    try:
        if enabled:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, request)
        yield lambda: requested
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _save_checkpoint(state, path):
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _zone_metrics(estimate, target, baseline):
    """按裁剪窗内的目标能量判定活跃区，返回区域级指标供验证汇总。"""
    centered = target - target.mean(dim=-1, keepdim=True)
    power = centered.square().mean(dim=-1)
    active = power > 1e-10

    def score(output):
        output = output - output.mean(dim=-1, keepdim=True)
        gain = (output * centered).mean(dim=-1) / power.clamp_min(1e-10)
        projected = gain[..., None] * centered
        ratio = (projected.square().mean(dim=-1) + 1e-10) / (
            (output - projected).square().mean(dim=-1) + 1e-10)
        return 10 * ratio.log10(), gain

    scores, gain = score(estimate)
    reference_scores, _ = score(baseline)
    metrics = {"si_sdr_db": scores[active], "si_sdri_db": (scores - reference_scores)[active],
               "empty_power": estimate.square().mean(dim=-1)[~active]}
    for index, zone in enumerate(("FL", "FR", "RL", "RR")):
        metrics[f"gain_{zone}"] = gain[:, index][active[:, index]]
    return {name: (values.sum().item(), values.numel()) for name, values in metrics.items()}


def train(dataset, *, mic_count=8, steps=12, batch_size=2, workers=0, width=16,
          seed=42, device="cpu", amp=False, resume=None, loss_name="l1", validation_batches=4, lr=0.001,
          model_name="neural_baseline_v0", crop_seconds=None, validation_interval=None,
          validation_samples=None, time_budget=None, validate_initial=False, epochs=None,
          lr_decay=None, keep_recent=0, keep_every=None, managed_run=None, poll_stop=None,
          l1_weight=0.1, warm_start=None, source_sha256=None, group_id=None,
          loss=None, optimizer=None, scheduler="exponential", gradient_clip=5.0, spatial_parameters=None, optimizer_parameters=None, training_calibration=None):
    from zonepick.training.components import validate_components

    validate_components(model_name, width, loss, optimizer, scheduler, gradient_clip)
    if not math.isfinite(l1_weight) or l1_weight < 0:
        raise ValueError("L1 权重须为有限非负数")
    if warm_start and (resume or not source_sha256):
        raise ValueError("预训练初始化需要独立来源及其 SHA-256")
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
        with _stop_request(world == 1 and current_thread() is main_thread()) as stop_requested:
            return _train(dataset, mic_count, steps, batch_size, workers, width, seed, device,
                          amp, resume, loss_name, validation_batches, lr, model_name, crop_seconds,
                          validation_interval, validation_samples, time_budget, validate_initial,
                          lambda: stop_requested() or (poll_stop is not None and poll_stop()),
                          perf_counter(), epochs, lr_decay, keep_recent, keep_every, managed_run, l1_weight, warm_start, source_sha256, group_id,
                          loss, optimizer, scheduler, gradient_clip, spatial_parameters, optimizer_parameters, training_calibration)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _train(dataset, mic_count, steps, batch_size, workers, width, seed, device,
           amp, resume, loss_name, validation_batches, lr, model_name, crop_seconds,
           validation_interval, validation_samples, time_budget, validate_initial, stop_requested, started, epochs, lr_decay,
           keep_recent, keep_every, managed_run, l1_weight, warm_start, source_sha256, group_id,
           custom_loss, optimizer_name, scheduler_name, gradient_clip, spatial_parameters, optimizer_parameters, training_calibration):
    from zonepick.calibration import multiply_training, training_gains
    from zonepick.training.components import combined_loss, spatial_options, torch_optimizer_options
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if world > 1 and (resume or warm_start):
        raise ValueError("DDP checkpoint resume is not yet supported")
    if min(steps, batch_size, width, validation_batches) < 1 or workers < 0 or lr <= 0:
        raise ValueError("Expected positive training options")
    if any(value is not None and (not np.isfinite(value) or value <= 0)
           for value in (validation_interval, validation_samples, time_budget)):
        raise ValueError("Expected positive validation options and time budget")
    if world > 1 and time_budget is not None:
        raise ValueError("Time budget is supported for single-process training")
    if amp and device.type != "cuda":
        raise ValueError("AMP is available for CUDA validation")
    spatial = model_name == "spatialnet_small"
    if spatial:
        from zonepick.training.spatialnet import fixed_zone_loss_components

        validation_interval = 100 if validation_interval is None else validation_interval
        loss_name = "zone_si_sdr"
        crop_seconds = 4 if crop_seconds is None else crop_seconds
    if loss_name not in {"l1", "mse", "zone_si_sdr"}:
        raise ValueError("Unsupported reconstruction loss")
    crop = round(crop_seconds * 16000) if crop_seconds is not None else None
    train_set = FourZoneDataset(dataset, "train", mic_count, samples=crop, seed=seed)
    val_set = FourZoneDataset(dataset, "val", mic_count, samples=crop, seed=seed)
    config = train_set.config
    train_config = (dict(name=model_name, mic_count=mic_count, **spatial_options(model_name, spatial_parameters)) if spatial
                    else dict(mic_count=mic_count, width=width))
    compatibility = dict(dataset_version=config["dataset_version"], split_hash=config["split_hash"],
                         batch_size=batch_size, seed=seed, amp=amp, lr=lr, loss=loss_name)
    frozen = training_gains(training_calibration, train_config, config, source_sha256 if warm_start else None)
    if frozen is not None:
        if not (warm_start or resume):
            raise ValueError("训练内固定增益须绑定预训练来源或原续训配置")
        compatibility["training_calibration"] = training_calibration
        frozen = torch.as_tensor(frozen, dtype=torch.float32, device=device)[None, :, None]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if spatial or crop is not None:
        compatibility["crop_samples"] = crop
    if custom_loss is not None:
        compatibility["loss"] = custom_loss
    elif loss_name == "zone_si_sdr":
        compatibility["l1_weight"] = l1_weight
    default_optimizer = "adam" if spatial else "adamw"
    if optimizer_name and optimizer_name != default_optimizer:
        compatibility["optimizer"] = optimizer_name
    if optimizer_parameters:
        compatibility["optimizer_parameters"] = optimizer_parameters
    if gradient_clip != 5.0:
        compatibility["gradient_clip"] = gradient_clip

    def compute_loss(prediction, target):
        if custom_loss is not None:
            return combined_loss(prediction, target, custom_loss)
        if spatial:
            return fixed_zone_loss_components(prediction, target, l1_weight)
        return _loss(prediction, target, loss_name, l1_weight), {}

    model = build_model(**train_config).to(device)
    source = None
    if warm_start:
        parent = read_checkpoint(warm_start, source_sha256)
        if parent["model_config"] != train_config:
            raise ValueError("预训练检查点与模型结构不兼容")
        model.load_state_dict(parent["model"], strict=True)
        path = Path(warm_start)
        source = dict(id=f"{path.parent.name}.{path.name}", sha256=source_sha256, step=parent["step"])
        del parent
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    network = (DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
               if world > 1 else model)
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[optimizer_name or default_optimizer](
        model.parameters(), lr=lr, **torch_optimizer_options(optimizer_parameters))
    gamma = lr_decay if lr_decay is not None else (0.99 if spatial else 0.995)
    if scheduler_name == "constant":
        gamma = 1.0
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
    bf16 = spatial and amp and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=amp and not bf16)
    step, epoch, consumed, best = 0, 0, 0, float("inf")
    best_checkpoint = None
    initialization = SPATIALNET_RANDOM_INITIALIZATION if spatial and not warm_start else None
    if resume:
        state = read_checkpoint(resume, source_sha256)
        initialization = state.get("initialization")
        previous = dict(state["compatibility"])
        if previous.get("loss") == "zone_si_sdr":
            previous.setdefault("l1_weight", 0.1)
        if (previous != compatibility or state["model_config"] != train_config or
                state.get("training_calibration") != training_calibration):
            raise ValueError("Checkpoint and current training configuration differ")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if not math.isclose(state["scheduler"]["gamma"], gamma):
            raise ValueError("续训须使用原学习率衰减系数")
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, epoch, consumed, best = (state[key] for key in ("step", "epoch", "consumed", "best"))
        best_checkpoint = state.get("best_checkpoint")
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    start_step = step
    run_dir = Path(managed_run) if managed_run else Path("runs") / run_name(
        model_name, mic_count, config["dataset_version"], f"{steps}steps")
    if world > 1:
        paths = [str(run_dir) if rank == 0 else None]
        dist.broadcast_object_list(paths, src=0)
        run_dir = Path(paths[0])
    run_key = run_dir.name
    checkpoint_dir = Path("checkpoints") / run_key
    start_epoch = epoch
    start_consumed = consumed
    requested_steps = steps
    if epochs is not None:
        per_rank = math.ceil(len(train_set) / world)
        steps = step_budget(steps, epochs, math.ceil(per_rank / batch_size), batch_size,
                            epoch=epoch, consumed=consumed)
    validation_count = min(len(val_set), validation_samples or validation_batches * batch_size)
    validation_indices = (val_set.validation_indices(validation_count) if validation_samples is not None
                          else list(range(validation_count)))
    if resume and state.get("validation_indices", validation_indices) != validation_indices:
        raise ValueError("Checkpoint and current validation samples differ")
    if rank == 0:
        checkpoint_dir.mkdir(parents=True)
        if best_checkpoint and Path(best_checkpoint).is_file():
            os.link(best_checkpoint, checkpoint_dir / "best.pt")
            best_checkpoint = str(checkpoint_dir / "best.pt")
        else:
            best_checkpoint, best = None, float("inf")
    validation = DataLoader(val_set, batch_size=batch_size, num_workers=workers,
                            sampler=validation_indices[rank::world],
                            generator=torch.Generator().manual_seed(seed))
    training_sampler = DistributedSampler(train_set, num_replicas=world, rank=rank, seed=seed) if world > 1 else None

    def totals(value, count):
        if world > 1:
            pair = torch.tensor([value, count], dtype=torch.float64, device=device)
            dist.all_reduce(pair)
            return pair.tolist()
        return value, count

    per_rank_samples = len(training_sampler) if training_sampler is not None else len(train_set)
    steps_per_epoch = math.ceil(per_rank_samples / batch_size)

    def state_dict():
        return dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), step=step, epoch=epoch,
                    consumed=consumed, best=best, best_checkpoint=best_checkpoint,
                    validation_indices=validation_indices, model_config=train_config, compatibility=compatibility,
                    initialization=initialization, training_world_size=world,
                    **({"pretrained_source": source} if source else {}),
                    **({"training_calibration": training_calibration} if training_calibration else {}),
                    torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                    cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)

    precision = "bf16" if bf16 else "fp16" if amp else "fp32"
    deadline = started + time_budget if time_budget is not None else float("inf")

    def stop_reason():
        if stop_requested():
            return "signal"
        if perf_counter() >= deadline:
            return "time_budget"
        return None

    progress = Progress(run_key, dataset=config["dataset_version"], device=device, mic_count=mic_count,
                        initial=start_step, total=start_step + steps, root=run_dir.parent) if rank == 0 else None
    logging = SummaryWriter(str(run_dir / "tensorboard")) if rank == 0 else nullcontext()
    csv_log = (run_dir / "training_history.csv").open("w", encoding="utf-8", newline="") if rank == 0 else nullcontext()
    latest = checkpoint_dir / "latest.pt"
    parameters = sum(parameter.numel() for parameter in model.parameters())
    gpu_uuid = str(torch.cuda.get_device_properties(device).uuid) if device.type == "cuda" else None
    if progress:
        details = dict(model=model_name, precision=precision, batch_size=batch_size, parameters=parameters,
                       gpu_uuid=gpu_uuid,
                       log=str(run_dir / "training_history.csv"), checkpoint=str(latest), epoch=epoch)
        progress.update(force=True, **details)
        print(f"{run_key} {details}", flush=True)

    fields = FIELDS if custom_loss is None else (*FIELDS, *(
        f"{prefix}_{index}_{term['id']}" for index, term in enumerate(custom_loss)
        for prefix in ("loss", "weighted")
    ))
    with logging as writer, csv_log as stream:
        history_writer = HistoryWriter(stream) if stream else None
        csv_writer = csv.DictWriter(history_writer, fieldnames=fields, lineterminator="\n") if stream else None
        if csv_writer:
            csv_writer.writeheader()
        last_flush = perf_counter()

        def log(split, value, **metrics):
            if writer:
                writer.add_scalar(f"loss/{split}", value, step)
                for name, metric in metrics.items():
                    if metric is not None:
                        writer.add_scalar(f"{split}/{name}", metric, step)
                row = dict.fromkeys(fields)
                row.update(step=step, split=split, loss=value, **metrics)
                csv_writer.writerow(row)

        def flush():
            nonlocal last_flush
            if writer:
                stream.flush()
                writer.flush()
                last_flush = perf_counter()

        def validate(*, save):
            # 验证使用 FP32 和独立加载器随机数，不改变随后训练的随机序列。
            model.eval()
            total, examples = 0.0, 0
            measures = {}
            try:
                with torch.inference_mode():
                    for mixture, target in validation:
                        mixture, target = mixture.to(device), target.to(device)
                        prediction = multiply_training(model(mixture), frozen)
                        loss, components = compute_loss(prediction, target)
                        for name, amount in components.items():
                            previous_amount, previous_count = measures.get(name, (0., 0))
                            measures[name] = previous_amount + amount.item() * len(mixture), previous_count + len(mixture)
                        total += loss.item() * len(mixture)
                        examples += len(mixture)
                        if spatial:
                            for name, (amount, count) in _zone_metrics(prediction, target, mixture[:, :1]).items():
                                previous_amount, previous_count = measures.get(name, (0., 0))
                                measures[name] = previous_amount + amount, previous_count + count
            finally:
                network.train()
            total, examples = totals(total, examples)
            value = total / examples
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite validation loss")
            metrics = {name: amount / count if count else None
                       for name, (amount, count) in measures.items()}
            if writer:
                log("val", value, **metrics)
                if save:
                    save_validation(value)
                progress.update(force=True, validation_loss=value,
                                **{f"val_{key}": metric for key, metric in metrics.items()})
                print(f"{run_key} step={step} val_loss={value:.5f} {metrics}", flush=True)
                flush()
            return value

        def save_validation(value):
            nonlocal best, best_checkpoint
            if value < best:
                best = value
                path = checkpoint_dir / "best.pt"
                best_checkpoint = str(path)
                _save_checkpoint(state_dict(), path)
            _save_checkpoint(state_dict(), latest)
            if keep_every and step % keep_every == 0:
                os.link(latest, checkpoint_dir / f"keep-{step}.pt")
            if keep_recent:
                os.link(latest, checkpoint_dir / f"step-{step}.pt")
                recent = sorted(checkpoint_dir.glob("step-*.pt"), key=lambda path: int(path.stem[5:]))
                for expired in recent[:-keep_recent]:
                    expired.unlink()
            progress.update(best_val_loss=best, latest_checkpoint=latest.name, best_checkpoint=best_checkpoint,
                            step=step, epoch=epoch)

        if validate_initial and not stop_reason():
            validate(save=False)
        validated_step = None
        while step < start_step + steps and not stop_reason():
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
            previous_update = perf_counter()
            for mixture, target in loader:
                if stop_reason():
                    break
                optimizer.zero_grad(set_to_none=True)
                mixture, target = mixture.to(device), target.to(device)
                with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16 if bf16 else torch.float16):
                    prediction = network(mixture)
                prediction = multiply_training(prediction, frozen)
                loss, components = compute_loss(prediction, target)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                if not spatial:
                    scheduler.step()
                step += 1
                consumed += len(mixture)
                epoch_complete = consumed == len(order)
                if epoch_complete:
                    epoch, consumed = epoch + 1, 0
                    if spatial:
                        scheduler.step()
                total, examples = totals(loss.item() * len(mixture), len(mixture))
                if writer:
                    metrics = dict(lr=scheduler.get_last_lr()[0], gradient_norm=gradient_norm.item(),
                                   step_seconds=perf_counter() - previous_update,
                                   device_memory_peak_bytes=torch.cuda.max_memory_allocated(device)
                                   if device.type == "cuda" else None)
                    if components and (step == start_step + 1 or step % 100 == 0 or step == start_step + steps):
                        metrics.update({name: value.detach().item() for name, value in components.items()})
                    if spatial:
                        amount, count = _zone_metrics(prediction.detach(), target, mixture[:, :1])["si_sdr_db"]
                        metrics["si_sdr_db"] = amount / count if count else None
                    log("train", total / examples, **metrics)
                    progress.update(step=step, epoch=epoch, batch=consumed, loss=total / examples, **metrics)
                    if perf_counter() - last_flush >= 2:
                        flush()
                finished = step == start_step + steps or stop_reason()
                if epoch_complete or finished or (validation_interval and step % validation_interval == 0):
                    value = validate(save=True)
                    validated_step = step
                previous_update = perf_counter()
                if epoch_complete or finished:
                    break
        if step > start_step and validated_step != step:
            value = validate(save=True)
        if step == start_step:
            if progress:
                progress.update(force=True, status="stopped", stop_reason=stop_reason())
            return {"run_id": run_key, "start_step": start_step, "end_step": step, "stop_reason": stop_reason()}
    if world > 1:
        # 分布式训练同步梯度，结束后检查各进程的参数是否一致。
        for parameter in model.parameters():
            reference = parameter.detach().clone()
            dist.broadcast(reference, src=0)
            if not torch.equal(parameter, reference):
                raise RuntimeError("DDP parameters differ across ranks")
    if rank != 0:
        return None
    loaded, state = load_model(latest, device)
    model.eval()
    with torch.inference_mode():
        probe = torch.from_numpy(val_set[0][0][None]).to(device)
        prediction = loaded(probe)
        if not torch.equal(prediction, multiply_training(model(probe), frozen)) or state["step"] != step:
            raise RuntimeError("Reloaded checkpoint disagrees with training state")
    sha = hashlib.sha256(latest.read_bytes()).hexdigest()
    resolved = dict(config, seed=seed, dataset_code_commit=config["code_commit"],
                    code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    evaluation_protocol="neural-training-validation-v1", reference=config["evaluation_protocol"],
                    train=compatibility, architecture=train_config, start_step=start_step,
                    validation_batches=validation_batches, validation_indices=validation_indices,
                    validation_interval=validation_interval, validate_initial=validate_initial, time_budget_s=time_budget,
                    workers=workers, requested_steps=requested_steps, planned_steps=steps, requested_epochs=epochs, start_epoch=start_epoch,
                    timezone=TIMEZONE.replace("/", "-"), keep_recent=keep_recent, keep_every=keep_every,
                    world_size=world, precision=precision,
                    optimizer=type(optimizer).__name__, gradient_clip=gradient_clip, scheduler_gamma=scheduler.gamma)
    if spatial:
        from zonepick.training.spatialnet import FFT_SIZE, HOP_SIZE, UPSTREAM
        resolved.update(upstream_commit=UPSTREAM, fft_size=FFT_SIZE, hop_size=HOP_SIZE)
    environment = {"torch": str(torch.__version__), "device": str(device).replace(":", "-")}
    if world > 1:
        environment["distributed_backend"] = dist.get_backend()
    if device.type == "cuda":
        environment.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device).replace(" ", "_"),
                           gpu_uuid=gpu_uuid, precision=precision)
    stats = dict(start_step=start_step, end_step=step, elapsed_s=perf_counter() - started,
                 checkpoint_reloaded=True, best_val_loss=best, last_val_loss=value,
                 train_steps=step - start_step, world_size=world, ddp_parameters_identical=world > 1,
                 parameters=parameters, reload_output_shape=list(prediction.shape), stop_reason=stop_reason() if step < start_step + steps else "steps",
                 best_checkpoint_id=(f"{Path(best_checkpoint).parent.name}.{Path(best_checkpoint).name}"
                                     if best_checkpoint else None),
                 latest_checkpoint_id=f"{run_key}.{latest.name}",
                 device_memory_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    if group_id:
        stats["group_id"] = group_id
    if source:
        stats["pretrained_source"] = source
    if resume:
        stats["resume_checkpoint_id"] = f"{Path(resume).parent.name}.{Path(resume).name}"
        stats["resume_checkpoint_sha256"] = source_sha256 or hashlib.sha256(Path(resume).read_bytes()).hexdigest()
    published_checkpoint = Path(best_checkpoint) if best_checkpoint else latest
    checkpoint = {"id": f"{published_checkpoint.parent.name}.{published_checkpoint.name}",
                  "sha256": hashlib.sha256(published_checkpoint.read_bytes()).hexdigest()}
    stats["latest_checkpoint_sha256"] = sha
    snapshots = []
    for path in sorted(checkpoint_dir.glob("*.pt")):
        if path == latest:
            snapshot_step, snapshot_epoch = step, epoch
        else:
            saved = torch.load(path, map_location="cpu", weights_only=False)
            snapshot_step, snapshot_epoch = saved["step"], saved["epoch"]
        snapshots.append(dict(id=f"{run_key}.{path.name}", step=snapshot_step, epoch=snapshot_epoch,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size))
    stats.update(epoch=epoch, steps_per_epoch=steps_per_epoch,
                 first_epoch_end=start_step + math.ceil((per_rank_samples - start_consumed) / batch_size),
                 checkpoint_snapshots=snapshots)
    if published_checkpoint != latest:
        stats["best_checkpoint_step"] = torch.load(
            published_checkpoint, map_location="cpu", weights_only=False)["step"]
    else:
        stats["best_checkpoint_step"] = step
    metadata = publication_metadata(resolved, run_key, datetime.now(ZoneInfo(TIMEZONE)).date().isoformat(),
                                    {model_name: {}}, environment, {"name": model_name, **train_config},
                                    checkpoint, step, "completed", (mic_count,))
    result = {"run_id": run_key, "checkpoint": str(latest), "best_checkpoint": best_checkpoint, **stats}
    dump(run_dir / COMPLETION, dict(config=resolved, metadata=metadata, statistics=stats, result=result,
                                   raw_sha256=history_writer.digest.hexdigest()))
    progress.update(force=True, status="completed", step=step, epoch=epoch)
    try:
        publication = publish(run_dir)
    except (ValueError, OSError, csv.Error) as error:
        return dict(result, publication_failure=str(error))
    progress.update(force=True, publication_run=publication.parent.name)
    return dict(result, run=str(publication))
