"""Stream local training records and derive a bounded public training curve."""
import csv
import hashlib
from itertools import islice
import math
import os
import stat
from collections import deque

FIELDS = ("step", "split", "loss", "si_sdr_db", "si_sdri_db", "empty_power",
          "gain_FL", "gain_FR", "gain_RL", "gain_RR", "lr", "gradient_norm",
          "step_seconds", "device_memory_peak_bytes", "negative_si_sdr",
          "reconstruction_l1", "weighted_l1", "empty_zone_loss")
WINDOW_METRICS = ("loss", "si_sdr_db", "gradient_norm", "step_seconds")


class HistoryWriter:
    """Keep the digest of the exact CSV bytes written by the trainer."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, text):
        count = self.stream.write(text)
        self.digest.update(text.encode("utf-8"))
        return count


def rows(path, digest=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Expected a regular training history")

        def lines():
            while line := stream.readline(8193):
                if len(line) > 8192:
                    raise ValueError("Oversized training history row")
                if digest is not None:
                    digest.update(line)
                yield line.decode("utf-8")

        reader = csv.DictReader(lines(), strict=True)
        fields = reader.fieldnames
        if (not fields or len(set(fields)) != len(fields) or not {"step", "split", "loss"} <= set(fields)
                or set(fields) - set(FIELDS)):
            raise ValueError("Invalid training history columns")
        previous = {}
        for row in reader:
            if None in row or None in row.values() or not row["loss"]:
                raise ValueError("Invalid training history row")
            split, step = row["split"], int(row["step"])
            if split not in ("train", "val") or step <= previous.get(split, -1):
                raise ValueError("Invalid training history step or split")
            if any(value and not math.isfinite(float(value))
                   for field, value in row.items() if field != "split"):
                raise ValueError("Nonfinite training history metric")
            previous[split] = step
            yield dict(row, step=step)


def summarize(path, start, end, *, epoch_steps=None, first_epoch_end=None, anchors=()):
    width = max(1, math.ceil((end - start) / 1000))
    digest = hashlib.sha256()
    headers = (*FIELDS, "record_kind", "window_start", "window_count")
    out = []
    window_count = 0
    window_first = window_last = None
    train_count = val_count = 0
    window_start = None
    sums, counts = {}, {}
    if epoch_steps and first_epoch_end is None:
        first_epoch_end = (start // epoch_steps + 1) * epoch_steps
    exact = {start + 1, end, *anchors}

    def flush():
        nonlocal window_count
        if window_count:
            out.append(dict(step=window_last, split="train_mean", record_kind="window_mean",
                            window_start=window_first, window_count=window_count,
                            **{key: total / counts[key] for key, total in sums.items()}))
        window_count = 0
        sums.clear()
        counts.clear()

    for row in rows(path, digest):
        step = row["step"]
        if not start <= step <= end:
            raise ValueError("Training history outside completed step range")
        if row["split"] == "val":
            out.append(dict(row, record_kind="observed"))
            val_count += 1
            continue
        train_count += 1
        if step != start + train_count:
            raise ValueError("Missing optimization step in training history")
        if step in exact or (first_epoch_end is not None and step >= first_epoch_end
                             and (step - first_epoch_end) % epoch_steps == 0):
            out.append(dict(row, record_kind="observed"))
        bucket = (step - start - 1) // width
        if width == 1:
            if not out or out[-1].get("step") != step or out[-1]["split"] != "train":
                out.append(dict(row, record_kind="observed"))
            continue
        if bucket != window_start:
            flush()
            window_start = bucket
            window_first = step
        window_last = step
        window_count += 1
        for key in WINDOW_METRICS:
            if value := row.get(key):
                sums[key] = sums.get(key, 0.0) + float(value)
                counts[key] = counts.get(key, 0) + 1
    flush()
    if train_count != end - start or not val_count:
        raise ValueError("Incomplete training history")
    out.sort(key=lambda row: (row["step"], row["split"]))
    return [dict.fromkeys(headers) | row for row in out], dict(
        schema_version=2, raw_sha256=digest.hexdigest(), raw_rows=train_count + val_count,
        train_rows=train_count, validation_rows=val_count, window_steps=width,
        aggregation="arithmetic_mean_by_step_window" if width > 1 else "observations",
        window_metrics=list(WINDOW_METRICS), epoch_steps=epoch_steps, first_epoch_end=first_epoch_end,
    )


def page(path, *, start=0, end=None, offset=None, limit=2000):
    if not 1 <= limit <= 2000 or start < 0 or (end is not None and end < start) or (offset or 0) < 0:
        raise ValueError("Invalid training history page")
    filtered = (row for row in rows(path) if row["step"] >= start and (end is None or row["step"] <= end))
    if offset is None:
        return list(deque(filtered, maxlen=limit))
    return list(islice(filtered, offset, offset + limit))
