"""Publish a completed training stage from its local completion record."""
import csv
import json
from pathlib import Path
import tempfile

from zonepick.datasets.generate import dump
from zonepick.experiments import _bundle, seal_run
from zonepick.experiments.history import summarize

COMPLETION = "training_complete.json"


def publish(directory):
    directory = Path(directory)
    completion = directory / COMPLETION
    if completion.is_symlink():
        raise ValueError("Invalid training completion record")
    record = json.loads(completion.read_text(encoding="utf-8"))
    stats = record["statistics"]
    if record["metadata"]["run_id"] != directory.name:
        raise ValueError("Training completion belongs to a different run")
    publication = directory / "publication"
    if publication.is_symlink():
        raise ValueError("Invalid training publication")
    if publication.is_dir():
        metadata, _ = _bundle(publication)
        if metadata != record["metadata"]:
            raise ValueError("Publication disagrees with training completion")
        return publication
    snapshots = stats.get("checkpoint_snapshots", [])
    history, provenance = summarize(directory / "training_history.csv", stats["start_step"],
                                    stats["end_step"], epoch_steps=stats.get("steps_per_epoch"),
                                    first_epoch_end=stats.get("first_epoch_end"),
                                    anchors=[item["step"] for item in snapshots])
    if record.get("raw_sha256", provenance["raw_sha256"]) != provenance["raw_sha256"]:
        raise ValueError("Training history checksum mismatch")
    with tempfile.TemporaryDirectory(prefix=".training-publication-", dir=directory) as tmp:
        staged = Path(tmp) / "publication"
        staged.mkdir()
        for name in ("config", "metadata"):
            dump(staged / f"{name}.json", record[name])
        dump(staged / "statistics.json", dict(stats, training_history=provenance))
        with (staged / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        seal_run(staged)
        staged.rename(publication)
    return publication
