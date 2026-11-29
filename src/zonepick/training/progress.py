"""Atomic progress snapshots for the read-only workbench."""
from pathlib import Path
import os
import time

from zonepick.datasets.generate import dump


def process_started(pid):
    """Linux process start ticks distinguish reused process IDs."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


class Progress:
    def __init__(self, run_id, *, dataset, device, mic_count, initial, total):
        self.path = Path("runs") / run_id / "progress.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start = time.perf_counter()
        self.initial = initial
        self.last = -float("inf")
        self.data = dict(run_id=run_id, dataset=dataset, device=str(device), mic=mic_count,
                         pid=os.getpid(), process_started=process_started(os.getpid()),
                         status="running", step=initial, target_step=total, epoch=0)
        self.update(force=True)

    def update(self, force=False, **values):
        self.data.update(values)
        now = time.perf_counter()
        if not force and now - self.last < 2:
            return
        elapsed = now - self.start
        speed = (self.data["step"] - self.initial) / elapsed if elapsed else 0
        self.data.update(elapsed=elapsed, speed=speed, updated=time.time(),
                         eta=(self.data["target_step"] - self.data["step"]) / speed if speed else None)
        dump(self.path, self.data)
        self.last = now
