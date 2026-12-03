"""从本地运行导出经过大小限制和校验和验证的科研档案。"""

import csv
import fcntl
import hashlib
import io
import json
import math
import os
from datetime import date
from pathlib import Path
import re
import tempfile


CATEGORIES = {
    "benchmark", "classical/identity", "classical/das", "classical/mvdr",
    "hybrid", "neural", "neural/spatialnet", "comparisons", "ablation", "generalization", "efficiency",
}
STATES = {"planned", "running", "completed", "failed", "invalidated"}
LEGACY_INDEX = (
    "experiment_id", "date", "category", "name", "algorithm", "mic_counts",
    "dataset_version", "code_commit", "evaluation_protocol", "status", "result_path",
)
INDEX = (*LEGACY_INDEX, "visibility")
TABLES = {
    "summary.csv", "per_zone_metrics.csv", "per_scene_metrics.csv", "training_history.csv",
}
JSON_FILES = {"statistics.json", "crosstalk_matrix.json"}
MAX_FILE = 5 * 1024 * 1024
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}\Z")
METADATA = {
    "run_id", "date", "code_commit", "dataset_version", "split_hash", "evaluation_protocol",
    "mic_counts", "algorithms", "model", "checkpoint", "seed", "environment",
    "training_steps", "splits", "status", "development_validation",
}
PRIVATE = re.compile(
    r"(^|[_-])(password|secret|token|credentials?|username|hostname|private_key|api_key|access_key)"
    r"($|[_-])", re.I,
)


def _token(value):
    if not isinstance(value, str) or not TOKEN.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"Invalid public identifier: {value!r}")
    return value


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _read(directory, name):
    path = directory / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE:
        raise ValueError(f"Expected a regular file of at most {MAX_FILE} bytes: {name}")
    data = path.read_bytes()
    if not data or len(data) > MAX_FILE:
        raise ValueError(f"Invalid file size: {name}")
    return data


def _public(value):
    if isinstance(value, dict):
        for key, item in value.items():
            _token(key)
            if PRIVATE.search(key) or key in {"speaker_id", "audio_id", "recording_id", "path"}:
                raise ValueError("Private field in publication bundle")
            _public(item)
    elif isinstance(value, list):
        for item in value:
            _public(item)
    elif isinstance(value, str):
        _token(value)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite numeric value")


def _json(data):
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    _public(value)
    return value


def _table(data):
    rows = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    header = next(rows, [])
    if not header or len(header) != len(set(header)):
        raise ValueError("Invalid CSV header")
    for name in header:
        _token(name)
        if (PRIVATE.search(name) or name in {"path", "speaker_id", "audio_id", "recording_id"}
                or name.endswith(("_path", "_speaker_id"))):
            raise ValueError("Private column in publication bundle")
    count = 0
    for row in rows:
        if len(row) != len(header):
            raise ValueError("Invalid CSV row width")
        for field in row:
            if field:
                try:
                    number = float(field)
                except ValueError:
                    _token(field)
                else:
                    if not math.isfinite(number):
                        raise ValueError("Nonfinite CSV value")
        count += 1
    if not count:
        raise ValueError("Empty metric table")


def _metadata(meta):
    if set(meta) != METADATA:
        raise ValueError("Invalid run metadata fields")
    date.fromisoformat(meta["date"])
    for name in ("run_id", "dataset_version", "evaluation_protocol"):
        _token(meta[name])
    if not re.fullmatch(r"[0-9a-f]{40}", meta["code_commit"]):
        raise ValueError("Expected full Git SHA")
    if meta["split_hash"] is not None and not re.fullmatch(r"[0-9a-f]{64}", meta["split_hash"]):
        raise ValueError("Expected SHA-256 split hash")
    if meta["status"] not in {"completed", "failed"}:
        raise ValueError("Expected a terminal run")
    if type(meta["development_validation"]) is not bool:
        raise ValueError("Expected a development-validation flag")
    if meta["dataset_version"].lower().startswith(("smoke", "pilot", "small")) and not meta["development_validation"]:
        raise ValueError("Smoke/Pilot/Small must be marked as development validation")
    counts = meta["mic_counts"]
    if not isinstance(counts, list) or len(counts) != len(set(counts)) or any(
        type(count) is not int or count not in (2, 3, 4, 6, 8) for count in counts
    ):
        raise ValueError("Invalid microphone layouts")
    for name in ("algorithms", "model", "environment", "splits"):
        if not isinstance(meta[name], dict):
            raise ValueError(f"Expected a mapping for {name}")
    if not meta["environment"]:
        raise ValueError("Missing runtime environment")
    for name in ("seed", "training_steps"):
        if meta[name] is not None and (type(meta[name]) is not int or meta[name] < 0):
            raise ValueError(f"Invalid {name}")
    checkpoint = meta["checkpoint"]
    if checkpoint is not None:
        if set(checkpoint) != {"id", "sha256"} or not re.fullmatch(r"[0-9a-f]{64}", checkpoint["sha256"]):
            raise ValueError("Expected a checkpoint ID and SHA-256")
        _token(checkpoint["id"])


def _bundle(source):
    manifest = _json(_read(source, "publication.json"))
    if set(manifest) != {"schema_version", "files"} or manifest["schema_version"] != 1:
        raise ValueError("Unsupported publication manifest")
    files = manifest["files"]
    required = {"config.json", "metadata.json"}
    allowed = required | TABLES | JSON_FILES
    if not isinstance(files, dict) or not required <= files.keys() <= allowed:
        raise ValueError("Unexpected or missing publication files")
    result = {}
    for name, digest in files.items():
        data = _read(source, name)
        if _hash(data) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        if name in TABLES:
            _table(data)
            data = data.replace(b"\r\n", b"\n")
        else:
            _json(data)
        result[name] = data
    meta = _json(result["metadata.json"])
    _metadata(meta)
    config = _json(result["config.json"])
    for field in ("dataset_version", "split_hash", "evaluation_protocol"):
        if field in config and config[field] != meta[field]:
            raise ValueError(f"Configuration disagrees with metadata: {field}")
    if "crosstalk_matrix.json" in result:
        for entry in _json(result["crosstalk_matrix.json"]).values():
            matrix = entry["values"]
            if len(matrix) != 4 or any(len(row) != 4 or any(type(x) not in (int, float) for x in row)
                                       for row in matrix):
                raise ValueError("Expected a 4 by 4 crosstalk matrix")
            _token(entry["metric"])
    if not (result.keys() & (TABLES | JSON_FILES)):
        raise ValueError("Run has no measurements or failure record")
    return meta, result


def seal_run(directory):
    """运行结束后，为已选定的公开文件生成校验清单。"""
    directory = Path(directory)
    files = {}
    for name in sorted({"config.json", "metadata.json"} | TABLES | JSON_FILES):
        if (directory / name).exists() or (directory / name).is_symlink():
            files[name] = _hash(_read(directory, name))
    manifest = directory / "publication.json"
    if manifest.exists():
        raise ValueError("Run already sealed")
    payload = _encoded({"schema_version": 1, "files": files})
    with tempfile.TemporaryDirectory(dir=directory, prefix=".seal-") as staging:
        staged = Path(staging)
        for name, digest in files.items():
            data = _read(directory, name)
            if _hash(data) != digest:
                raise ValueError("Run changed while sealing")
            (staged / name).write_bytes(data)
        (staged / manifest.name).write_bytes(payload)
        _bundle(staged)
        os.link(staged / manifest.name, manifest)


def _encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _atomic_write(path, payload):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".archive-") as staging:
        temporary = Path(staging) / path.name
        temporary.write_bytes(payload)
        os.replace(temporary, path)


def _index(root):
    with (root / "INDEX.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) not in (LEGACY_INDEX, INDEX):
            raise ValueError("Invalid experiment index header")
        return {row["experiment_id"]: {"visibility": "research", **row} for row in reader}


def _write_index(root, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, INDEX, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[key] for key in sorted(rows))
    _atomic_write(root / "INDEX.csv", output.getvalue().encode())


def _review_note(path):
    data = _read(path.parent, path.name)
    note = data.decode("utf-8")
    if not note.strip() or re.search(
        r"(?i)(?:https?://[^\s/]+@|-----BEGIN |~?/+(?:root|home|mnt|scratch|tmp|etc|srv)/"
        r"|[A-Z]:\\\\|(?:password|secret|token|api_key)\s*[:=])", note
    ):
        raise ValueError("Review the publication note for private paths or credentials")
    return data


def export_run(source, root, category, slug, note=None, experiment_id=None, *, figures=False, visibility=None, stage_review=False, managed=False, allow_comparison=False):
    """归档一条不可覆盖的运行记录。指定已有实验编号可添加复跑。"""
    if visibility not in (None, "research", "development"):
        raise ValueError("Unknown experiment visibility")
    if category not in CATEGORIES:
        raise ValueError("Unknown experiment category")
    if not re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", slug):
        raise ValueError("Expected a lowercase experiment slug")
    source, root = Path(source), Path(root)
    meta, results = _bundle(source)
    if stage_review:
        results["stage_review.md"] = _review_note(Path(note))
    run_id = meta["run_id"]
    with (root / ".archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = _index(root) if (root / "INDEX.csv").is_file() else {}
        archives = {}
        for item in [*root.glob("**/EXP-*"), *root.glob("**/R-*")]:
            match = re.fullmatch(r"(EXP-\d{4,}|R-[a-f0-9]{32})_.+", item.name)
            if match and item.is_dir():
                key = match[1]
                if key in archives or item.is_symlink():
                    raise ValueError("Duplicate or linked experiment directory")
                archives[key] = item
        for key, directory in archives.items():
            prior = directory / "repetitions" / run_id
            if prior.is_dir():
                if (key != (experiment_id or key) or directory.parent != root / category
                        or directory.name != f"{key}_{slug}" or prior.is_symlink()
                        or any(_read(prior, name) != data for name, data in results.items())
                        or {file.name for file in prior.iterdir() if file.is_file()} != results.keys()):
                    raise ValueError("Run ID already archived with different content or identity")
                experiment_id = key
                break
        key = experiment_id
        if key is None:
            if note is None:
                raise ValueError("A new experiment requires a reviewed Markdown note")
            last = max((int(item[4:]) for item in rows.keys() | archives.keys() if item.startswith("EXP-")), default=0)
            key = f"EXP-{last + 1:04d}"
        elif key not in archives and not (managed and re.fullmatch(r"R-[a-f0-9]{32}", key)):
            raise ValueError("Unknown experiment ID")
        relative = Path(category) / f"{key}_{slug}"
        directory = root / relative
        if key in archives and directory != archives[key]:
            raise ValueError("Category and slug must match the existing experiment")
        existing = rows.get(key)
        if existing and visibility and visibility != existing["visibility"]:
            raise ValueError("Existing experiment visibility cannot change during export")
        if (directory / "INVALIDATED.md").exists() or (existing and existing["status"] == "invalidated"):
            raise ValueError("Invalidated experiments are immutable")
        before = []
        repetitions = directory / "repetitions"
        if repetitions.exists():
            before = [_json(_read(path, "metadata.json")) for path in sorted(repetitions.iterdir())
                      if path.is_dir() and not path.name.startswith(".")]
        invariants = ("dataset_version", "split_hash", "evaluation_protocol", "development_validation")
        if not allow_comparison and any(any(old[field] != meta[field] for field in invariants) for old in before):
            raise ValueError("Repeated runs must use the same dataset, split and protocol")
        destination = repetitions / run_id
        if not destination.exists():
            parent = repetitions if directory.exists() else directory.parent
            parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=parent, prefix=".archive-") as staging:
                staged = Path(staging) / "publish"
                staged_run = staged if directory.exists() else staged / "repetitions" / run_id
                staged_run.mkdir(parents=True)
                for name, data in results.items():
                    (staged_run / name).write_bytes(data)
                if figures:
                    from .figures import render
                    render(staged_run)
                if not directory.exists():
                    (staged / "README.md").write_bytes(_review_note(Path(note)))
                os.rename(staged, destination if directory.exists() else directory)
        records = {record["run_id"]: record for record in [*before, meta]}
        first = min(records.values(), key=lambda item: (item["date"], item["run_id"]))
        rows[key] = dict(
            experiment_id=key, date=first["date"], category=category, name=slug,
            algorithm="|".join(sorted({name for item in records.values() for name in item["algorithms"]})),
            mic_counts="|".join(map(str, sorted({n for item in records.values() for n in item["mic_counts"]}, reverse=True))),
            dataset_version=first["dataset_version"], code_commit=first["code_commit"],
            evaluation_protocol=first["evaluation_protocol"],
            status="completed" if any(item["status"] == "completed" for item in records.values()) else "failed",
            result_path=relative.as_posix(), visibility=(existing or {}).get("visibility", visibility or "research"),
        )
        _write_index(root, rows)
    return directory


def invalidate(root, experiment_id, reason):
    """登记失效原因并保留原始运行记录。"""
    root = Path(root)
    with (root / ".archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = _index(root)
        row = rows[experiment_id]
        path = root / row["result_path"] / "INVALIDATED.md"
        payload = _review_note(Path(reason))
        if path.exists() and path.read_bytes() != payload:
            raise ValueError("Existing invalidation reason differs")
        _atomic_write(path, payload)
        row["status"] = "invalidated"
        _write_index(root, rows)


def read_archive(root, experiment_id=None):
    """读取实验索引中登记的公开归档。"""
    root = Path(root).resolve()
    rows = _index(root)
    if experiment_id is None:
        return list(rows.values())
    if experiment_id not in rows:
        raise FileNotFoundError("Experiment not found")
    entry = rows[experiment_id]
    directory = (root / entry["result_path"]).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Experiment is outside the archive")
    runs = []
    for run in sorted((directory / "repetitions").iterdir()):
        if run.is_symlink() or not run.is_dir() or run.name.startswith("."):
            continue
        result = {"metadata": _json(_read(run, "metadata.json"))}
        for name in ("summary.csv", "per_zone_metrics.csv", "crosstalk_matrix.json", "statistics.json"):
            if (run / name).is_file():
                data = _read(run, name)
                result[name] = (_json(data) if name.endswith(".json") else
                                list(csv.DictReader(io.StringIO(data.decode("utf-8")))))
        runs.append(result)
    return {"experiment": entry, "runs": runs}
