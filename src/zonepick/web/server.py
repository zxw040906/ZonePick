"""ZonePick v0.1-B 最小网页服务。

仅用 Python 标准库 http.server 提供静态页面和少量 JSON 接口；所有声学计算
仍然交给 zonepick.application.run / zonepick.workbench.compare，保证网页与
命令行复用同一应用层与同一公平评测口径。
"""

from http.server import BaseHTTPRequestHandler
import json
import subprocess
import mimetypes
import hashlib
import os
from pathlib import Path
import re
from urllib.parse import parse_qs, unquote, urlsplit

from zonepick.application import resolve_geometry, run
from zonepick.application.datasets import dataset_paths, read_mapping

PROJECT_ROOT = Path(__file__).resolve().parents[3]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
SCENARIO_ROOT = PROJECT_ROOT / "configs" / "scenarios"
RUN_ID_PATTERN = re.compile(r"^[0-9]{8}T[0-9]{6}-[0-9a-f]{12}$")
SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")
WAV_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_\-]+\.wav$")
AUDIO_NAMES = ("mixture.wav", "reference_mic.wav", "enhanced.wav", "target.wav", "interference.wav")
STATIC_FILES = {"archive-evidence.js", "workflows.js", "scene-lab.js", "scene-lab.css", "presentation.js", "presentation.css", "analysis.css", "analysis.js", "studio.css", "studio.js", "exp.css", "metrics-table.js", "shell.js", "tasks.js", "operations.css", "index.html", "app.html", "app.css", "app.js", "scene.js", "ui.js", "pages.js", "console.js", "evaluations.js", "research.js", "training-charts.js", "time-series.js", "models.js", "groups.js", "training-components.js", "calibration.js", "inference.js", "zones.js", "evaluation-metrics.js"}
WORKBENCH_REVISION = "B18"
PAGES = {"/scene-lab", "/presentation", "/", "/scene", "/experiments", "/evaluations", "/training", "/models", "/datasets", "/system"}


def list_scenarios():
    """返回 configs/scenarios 下可用的预设场景名。"""
    if not SCENARIO_ROOT.is_dir():
        return []
    return sorted(path.stem for path in SCENARIO_ROOT.glob("*.json") if path.is_file())


def load_scenario(name):
    """按预设名读取场景配置，拒绝路径穿越。"""
    if not isinstance(name, str) or name not in list_scenarios():
        raise ValueError(f"未知预设场景: {name}")
    return read_mapping(SCENARIO_ROOT / f"{name}.json")


def geometry_payload(config, datasets=None):
    """解析场景真实几何（麦克风/声源坐标），供预览画图。

    实测场景需要数据集才能拿到坐标；数据不可用时返回空几何并在 reason 中说明，
    前端据此显示提示而不是画一张空图。几何只用于可视化，不参与推理。
    """
    try:
        microphones, positions = resolve_geometry(config, datasets) if datasets else (
            config.get("microphones", []),
            [s["position"] for s in config.get("sources", []) if "position" in s],
        )
        return {
            "microphones": microphones,
            "sources": [{"index": i, "position": p} for i, p in enumerate(positions)],
            "reason": None,
        }
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        return {
            "microphones": config.get("microphones", []),
            "sources": [
                {"index": i, "position": s["position"]}
                for i, s in enumerate(config.get("sources", [])) if "position" in s
            ],
            "reason": str(error),
        }


def scenario_summary(name, config, datasets=None):
    """给前端的预设摘要：中文名、区域默认值、噪声提示与可直接画图的真实几何。"""
    return {
        "name": name,
        "label": config.get("label") or name,
        "backend": config.get("backend"),
        "region": config.get("region", {}),
        "noise_hint": config.get("noise_hint"),
        "geometry": geometry_payload(config, datasets),
    }


# ---- 自定义场景：只接受白名单字段与严格类型，写回 configs/scenarios/<name>.json ----
CUSTOM_SCENARIO_KEYS = {
    "label", "backend", "sample_rate", "samples", "seed", "microphones",
    "channels", "reference_channel", "region", "sources", "array_id",
    "das", "noise_hint", "input_wav",
}
VALID_BACKENDS = {"free_field", "dechorate", "mcvampire", "recording"}


def _validate_sources(sources):
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources 须为非空数组")
    result = []
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("每个声源须为对象")
        item = dict(source)
        if not isinstance(item.get("file"), str) or not item["file"]:
            raise ValueError("声源 file 须为非空字符串")
        if "position" in item:
            pos = item["position"]
            if (not isinstance(pos, (list, tuple)) or len(pos) != 3
                    or any(type(v) not in (int, float) for v in pos)):
                raise ValueError("声源 position 须为三个数字 [x, y, z]")
            item["position"] = list(pos)
        if "gain" in item and type(item["gain"]) not in (int, float):
            raise ValueError("声源 gain 须为数字")
        if "azimuth" in item and type(item["azimuth"]) not in (int, float):
            raise ValueError("声源 azimuth 须为数字")
        if "seat" in item and type(item["seat"]) is not int:
            raise ValueError("声源 seat 须为整数")
        result.append(item)
    return result


def parse_custom_scenario(payload):
    """把前端提交的自定义场景校验成可直接交给 application.run 的 config。

    以 base 预设为模板（保证数据集路径与实测阵列几何合法），仅覆盖白名单字段；
    名称须匹配 SAFE_NAME_PATTERN，避免路径穿越或覆盖既有预设。
    """
    if not isinstance(payload, dict):
        raise ValueError("请求体须为 JSON 对象")
    name = payload.get("name")
    if not isinstance(name, str) or not SAFE_NAME_PATTERN.fullmatch(name):
        raise ValueError("场景名须为 1–128 位字母、数字、下划线或连字符")
    if (SCENARIO_ROOT / f"{name}.json").exists():
        raise ValueError("该场景名已存在，请换一个")
    base = payload.get("base")
    config = dict(load_scenario(base)) if base else {}
    if not config:
        raise ValueError("须选择载入一个基础预设场景")
    overrides = payload.get("config") or {}
    if not isinstance(overrides, dict):
        raise ValueError("config 须为对象")
    unknown = set(overrides) - CUSTOM_SCENARIO_KEYS
    if unknown:
        raise ValueError(f"不支持的自定义字段: {', '.join(sorted(unknown))}")
    backend = overrides.get("backend", config.get("backend"))
    if backend not in VALID_BACKENDS:
        raise ValueError(f"未知 backend: {backend}")
    config.update(overrides)
    config["backend"] = backend
    config["label"] = overrides.get("label") or f"自定义 · {name}"
    if "region" in overrides or not config.get("region"):
        config["region"] = parse_region(overrides.get("region", config.get("region")))
    for key in ("sample_rate", "samples", "seed", "reference_channel", "array_id"):
        if key in config and type(config[key]) is not int:
            raise ValueError(f"{key} 须为整数")
    if "sample_rate" not in config or config["sample_rate"] <= 0:
        raise ValueError("须提供正整数 sample_rate")
    if "samples" not in config or config["samples"] <= 0:
        raise ValueError("须提供正整数 samples")
    if "microphones" in config:
        mics = config["microphones"]
        if (not isinstance(mics, list) or not mics
                or any(not isinstance(m, (list, tuple)) or len(m) != 3
                       or any(type(v) not in (int, float) for v in m) for m in mics)):
            raise ValueError("microphones 须为三维坐标数组")
        config["microphones"] = [list(m) for m in mics]
    if "channels" in config:
        channels = config["channels"]
        if (not isinstance(channels, list) or not channels
                or any(type(c) is not int or c < 0 for c in channels)):
            raise ValueError("channels 须为非负整数数组")
        config["channels"] = channels
    reference = config.get("reference_channel", 0)
    if type(reference) is not int or not 0 <= reference < len(config.get("channels", [0])):
        raise ValueError("reference_channel 须为所选通道内的有效索引")
    if "sources" in config:
        config["sources"] = _validate_sources(config["sources"])
    elif not config.get("sources"):
        raise ValueError("须提供 sources 声源列表")
    if "das" in config:
        das = config["das"]
        if not isinstance(das, dict):
            raise ValueError("das 须为对象")
        for key in ("n_fft", "sound_speed"):
            if key in das and type(das[key]) not in (int, float):
                raise ValueError(f"das.{key} 须为数字")
    if "noise_hint" in config and not isinstance(config["noise_hint"], dict):
        raise ValueError("noise_hint 须为对象")
    return name, config


def save_custom_scenario(name, config):
    """把校验后的自定义场景落盘，之后即可像普通预设一样被选择/运行。"""
    path = SCENARIO_ROOT / f"{name}.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def parse_region(value):
    """校验前端提交的区域参数，返回可写回场景的 region 对象。"""
    if not isinstance(value, dict):
        raise ValueError("区域参数须为对象")
    center = value.get("center")
    if (not isinstance(center, (list, tuple)) or len(center) != 2
            or any(type(number) not in (int, float) for number in center)):
        raise ValueError("圆心须为两个数字 [x, y]")
    radius = value.get("radius")
    height = value.get("steering_height")
    if type(radius) not in (int, float) or radius <= 0:
        raise ValueError("区域半径须为正数")
    if type(height) not in (int, float):
        raise ValueError("指向高度须为数字")
    return {"center": list(center), "radius": radius, "steering_height": height}


def _compare_dirs(root):
    """公平对比记录的候选父目录：产物根目录本身，以及其下的 compare/ 子目录。

    main.py 把对比写到 runs/compare/<run_id>/，而普通 CLI 可能直接写到
    runs/<run_id>/；两处都要能列出、读取与提供音频。
    """
    root = Path(root)
    parents = [root]
    compare = root / "compare"
    if compare.is_dir():
        parents.append(compare)
    return parents


def resolve_noise_config(config, cli_enabled=False):
    """按场景 noise_hint 构造噪声配置；命令行 --noise 可强制开启。"""
    from zonepick.workbench.noise import noise_config_from_hint
    hint = config.get("noise_hint")
    override = True if cli_enabled else (False if hint is None else None)
    return noise_config_from_hint(hint, override_enabled=override)


def _find_compare_dir(root, run_id):
    """按 run_id 找到实际存放对比产物的目录，找不到返回 None。"""
    if not isinstance(run_id, str) or not SAFE_NAME_PATTERN.fullmatch(run_id):
        raise ValueError("对比记录名不合法")
    for parent in _compare_dirs(root):
        candidate = parent / run_id
        if candidate.is_dir() and (candidate / "manifest.json").is_file():
            return candidate
    return None


def list_compare_runs(root):
    """列出所有公平对比记录（含 manifest.json 的子目录）。"""
    runs = []
    for parent in _compare_dirs(root):
        for directory in sorted(parent.iterdir()):
            if not directory.is_dir() or not (directory / "manifest.json").is_file():
                continue
            manifest = read_mapping(directory / "manifest.json")
            scenario = manifest.get("scenario") or {}
            backend = scenario.get("backend", "")
            runs.append({
                "run_id": directory.name,
                "scenario": scenario.get("name") or backend,  # 配置文件通常无 name，回落显示 backend
                "backend": backend,
                "algorithms": manifest.get("algorithms", []),
            })
    return runs


def load_compare_run(root, run_id):
    """读取一次公平对比的完整清单与各算法指标。"""
    directory = _find_compare_dir(root, run_id)
    if directory is None:
        raise FileNotFoundError("对比记录不存在")
    manifest = read_mapping(directory / "manifest.json")
    scores = {}
    for algorithm in manifest.get("algorithms", []):
        path = directory / f"{algorithm}.metrics.json"
        if path.is_file():
            scores[algorithm] = read_mapping(path)
    return {
        "run_id": run_id,
        "scenario": manifest.get("scenario", {}),
        "algorithms": manifest.get("algorithms", []),
        "summary": manifest.get("summary", scores),
        "scores": scores,
        "audio": {name: f"/api/audio/{run_id}/{name}.wav"
                  for name in manifest.get("algorithms", [])
                  if (directory / f"{name}.wav").is_file()},
    }


def build_handler(output_root, datasets=None, *, workbench=None, identity=None, request_logging=True,
                  commit=None, config_sources=()):
    """构造请求处理器；datasets 显式传入时优先使用（便于测试）。"""
    root = Path(output_root)

    def resolve_datasets():
        if datasets is not None:
            return datasets
        local = PROJECT_ROOT / "configs" / "local" / "datasets.yaml"
        return dataset_paths(str(local) if local.is_file() else None)

    from zonepick.web.workbench import Workbench
    workbench = workbench or Workbench(PROJECT_ROOT, root, resolve_datasets)
    assets = {name: (STATIC_ROOT / name).read_bytes() for name in STATIC_FILES}
    commit = commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    identity = identity or hashlib.sha256(str(PROJECT_ROOT).encode()).hexdigest()[:16]

    class ZonePickHandler(BaseHTTPRequestHandler):
        server_version = "ZonePickWeb/2.0"

        def log_message(self, format, *args):
            if request_logging:
                super().log_message(format, *args)

        def _send(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _send_error(self, status, message):
            self._send_json(status, {"error": str(message)})

        def _audio(self, body):
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            size = len(body)
            start, end, response = 0, size - 1, 200
            if match and any(match.groups()):
                if match[1]:
                    start = int(match[1])
                    end = min(int(match[2]), end) if match[2] else end
                else:
                    start = max(0, size - int(match[2]))
                response = 206 if start <= end else 416
            self.send_response(response)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "private, max-age=3600")
            if response == 416:
                self.send_header("Content-Range", f"bytes */{size}")
                body = b""
            elif response == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                body = body[start:end + 1]
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _v2(self, route, params):
            names = ("dataset", "split", "scene", "mic", "algorithm", "checkpoint")
            scene_args = lambda: [int(params[k]) if k == "mic" else params.get(k, "") for k in names]
            if route == "health":
                self._send_json(200, {"service": "ZonePick", "identity": identity, "version": 2,
                                      "training_console": hasattr(workbench, "jobs"), "revision": WORKBENCH_REVISION,
                                      "commit": commit, "pid": os.getpid(), "cwd": os.getcwd(),
                                      "port": self.server.server_port, "config_sources": list(config_sources)})
            elif route == "scene":
                self._send_json(200, workbench.scene(*scene_args(), output_mode=params.get("output_mode", "deployment"),
                                                        calibration_id=params.get("calibration_id")))
            elif route == "audio":
                self._audio(workbench.audio(*scene_args(), params["kind"], params["channel"],
                                                 **{key: params[key] for key in ("output_mode", "calibration_id", "encoding")
                                                    if key in params}))
            elif route in ("scene-lab-catalog","scene-lab-records","scene-lab-result","scene-lab-audio"):
                from zonepick.workbench.scene_lab import SceneLab

                lab = SceneLab(workbench)
                if route == "scene-lab-catalog":
                    self._send_json(200, lab.catalog(params.get("q","")))
                elif route == "scene-lab-records":
                    self._send_json(200, lab.records())
                elif route == "scene-lab-result":
                    self._send_json(200, lab.result(params["id"]))
                else:
                    self._audio(lab.audio(params["id"], params["event"], params["kind"],
                                          params["channel"], params.get("model")))
            elif route == "diagnostic-audio":
                self._audio(workbench.diagnostic_audio(params["id"], params["run"], params["name"]))
            elif route == "research":
                catalog = workbench.jobs.research()
                self._send_json(200, dict(experiments=catalog.entries(trash=params.get("trash") == "1"),
                                          tags=catalog.state()["tags"]))
            elif route == "calibrations":
                from zonepick.workbench.calibrations import catalog

                self._send_json(200, catalog(workbench.jobs))
            elif route == "evaluation-profiles":
                from zonepick.workbench.evaluation_profiles import Protocols

                self._send_json(200, Protocols(workbench.jobs).list(params["id"]))
            elif route == "evaluation-collections":
                from zonepick.workbench.evaluation_profiles import Collections, collection_detail

                self._send_json(200, collection_detail(workbench.jobs, params["id"], params["collection"])
                                if params.get("collection") else Collections(workbench.jobs).list(params["id"]))
            elif route == "research-groups":
                from zonepick.workbench.groups import Groups

                self._send_json(200, Groups(workbench.jobs).list(params["id"]))
            elif route == "research-workflows":
                from zonepick.workbench.workflows import Workflows

                flows = Workflows(workbench)
                self._send_json(200, flows.report(params["id"], params["report"]) if params.get("report")
                                else flows.get(params["id"], params["workflow"]) if params.get("workflow")
                                else flows.list(params["id"]))
            elif route == "research-workflow-reports":
                from zonepick.workbench.workflows import Workflows

                self._send_json(200, Workflows(workbench).reports(params["id"]))
            elif route == "research-group-results":
                from zonepick.workbench.groups import results_for

                self._send_json(200, results_for(workbench, params["id"]))
            elif route == "models":
                self._send_json(200, workbench.models(include_invalidated=params.get("invalidated") == "1"))
            elif route == "research-impact":
                owner = workbench.jobs.research().get(params["id"], include_deleted=True)
                if owner is None:
                    raise FileNotFoundError("实验不存在")
                details = workbench.experiment(params["id"])
                runs = [{
                    "stage": run["metadata"]["run_id"], "checkpoint": run["metadata"].get("checkpoint"),
                    "latest": (run.get("statistics.json") or {}).get("latest_checkpoint_id"),
                    "attachments": run["attachments"],
                } for run in details["runs"]]
                from zonepick.experiments.evaluations import EvaluationArchive
                evaluations = EvaluationArchive(workbench.archive, params["id"]).all_latest() if runs else []
                self._send_json(200, dict(runs=runs, evaluations=len(evaluations)))
            elif route == "tasks":
                from zonepick.workbench.actions import recent
                from zonepick.workbench.groups import Groups
                from zonepick.workbench.workflows import Workflows

                records = workbench.jobs.list()
                history = params.get("history") == "1"
                compact = params.get("compact") == "1"
                active = {"running", "queued", "paused"}
                groups = Groups(workbench.jobs).records() if compact else {}

                def task(row):
                    if not compact:
                        return row
                    keep = ("run_id", "kind", "status", "date", "source_run", "experiment_id", "group_id", "group_name",
                            "waiting_reason", "failure", "archive_failure", "publication_failure", "evaluation_id", "invalidation")
                    payload = {key: row[key] for key in keep if key in row}
                    if row.get("group_id") in groups:
                        payload["group_name"] = groups[row["group_id"]]["name"]
                    for key, fields in {
                        "config": ("model_name", "dataset", "mic_count", "device"),
                        "physical_gpu": ("index", "uuid"),
                        "progress": ("step", "target_step", "eta", "elapsed", "device_memory_peak_bytes", "percent",
                                     "scenes_done", "scenes_total", "latest_checkpoint", "best_checkpoint"),
                        "result": ("latest_checkpoint_id", "best_checkpoint_id", "evaluation_id", "revision"),
                    }.items():
                        data = row.get(key)
                        if data:
                            payload[key] = {field: data[field] for field in fields if field in data}
                    return payload

                rows = [task(row) for index, row in enumerate(records)
                        if history or index < 30 or row["status"] in active]
                flows = [item for item in Workflows(workbench).tasks() if history or item["status"] in active]
                self._send_json(200, {"jobs": rows, "actions": recent(workbench, limit=None if history else 20)+flows})
            elif route == "task-log":
                from zonepick.workbench.actions import log
                from zonepick.workbench.workflows import Workflows

                if params.get("workflow") == "1":
                    self._send_json(200, Workflows(workbench).log(params["id"]))
                else:
                    self._send_json(200, log(workbench, params["id"]) if params.get("action") == "1"
                                    else workbench.jobs.log(params["id"]))
            elif route == "action-status":
                from zonepick.workbench.actions import status
                self._send_json(200, status(workbench, params["id"]))
            elif route == "training-queue":
                self._send_json(200, workbench.jobs.queue.status())
            elif route == "training-settings":
                self._send_json(200, workbench.jobs.settings())
            elif route == "training-series":
                from zonepick.workbench.series import training_series
                self._send_json(200, training_series(workbench.jobs))
            elif route == "training-runs":
                rows = workbench.jobs.list()
                if params.get("view") == "console":
                    rows = [row for row in rows if
                            (row["kind"] != "evaluate" or not row.get("experiment_id")) and
                            ("experiment" not in params or row.get("experiment_id") == params["experiment"]) and
                            ("group" not in params or row.get("group_id") == params["group"])]
                    selected = next((row for row in rows if row["run_id"] == params.get("selected")),
                                    rows[0] if rows else None)
                    keys = ("run_id", "kind", "status", "date", "experiment_id", "group_id", "physical_gpu")
                    rows = {"selected": selected, "runs": [
                        {key: row[key] for key in keys if key in row} |
                        {"invalidation": bool(row.get("invalidation"))} for row in rows]}
                self._send_json(200, rows)
            elif route == "training-run":
                self._send_json(200, workbench.jobs.get(params["id"]))
            elif route == "training-log":
                self._send_json(200, workbench.jobs.log(params["id"]))
            elif route == "training-result":
                directory = workbench.jobs.directory(params["id"]) / "publication"
                self._send_json(200, {name: json.loads((directory / f"{name}.json").read_text())
                                      for name in ("metadata", "statistics")})
            elif route == "training-history":
                from zonepick.experiments.history import page
                from zonepick.workbench.jobs import local_child

                directory = workbench.jobs.directory(params["id"])
                path = local_child(directory, "training_history.csv")
                number = lambda key: int(params[key]) if key in params else None
                history = page(path,
                    start=number("start") or 0, end=number("end"), offset=number("offset"),
                    limit=number("limit") if "limit" in params else 2000)
                self._send_json(200, [dict(row, step=str(row["step"])) for row in history])
            elif route == "experiment-evaluations":
                self._send_json(200, workbench.evaluations(params["id"]))
            elif route == "evaluation-analysis-sources":
                from zonepick.workbench.statistics_lab import sources
                self._send_json(200, sources(workbench, params.get("id")))
            elif route == "evaluation-tasks":
                self._send_json(200, workbench.evaluation_tasks(params["id"]))
            elif route == "evaluation-rows":
                self._send_json(200, workbench.evaluation_rows(params["id"], params["evaluation"],
                     int(params.get("revision", 0)), params["algorithm"], int(params.get("page", 1)),
                     **{k: params[k] for k in ("zone", "scene_filter", "sort", "order") if k in params}))
            elif route == "evaluation-summary":
                import csv
                job = workbench.jobs.get(params["id"])
                if job.get("evaluation_id") and job["status"] == "archived":
                    from zonepick.experiments.evaluations import EvaluationArchive
                    archive = EvaluationArchive(workbench.archive, job["experiment_id"])
                    self._send_json(200, archive.describe(archive.latest(job["evaluation_id"]))["summary"])
                else:
                    directory = workbench.jobs.directory(params["id"]) / "publication"
                    with (directory / "summary.csv").open() as stream:
                        self._send_json(200, list(csv.DictReader(stream)))
            elif route == "storage":
                self._send_json(200, workbench.results.inventory())
            elif route == "datasets":
                self._send_json(200, workbench.datasets(details=params.get("details") == "1"))
            elif route == "system":
                view = params.get("view")
                if view == "training":
                    self._send_json(200, {"training": workbench.training_status()})
                else:
                    self._send_json(200, workbench.system(checkpoints=view != "summary"))
            elif route == "experiment":
                self._send_json(200, workbench.experiment(params["id"]))
            elif route == "scene-metrics":
                self._send_json(200, workbench.scene_metrics(params["id"], params["run"],
                                                            int(params.get("page", 1)), params.get("algorithm")))
            elif route == "attachment":
                file = workbench.attachment(params["id"], params["run"], params["file"])
                if file.suffix == ".wav":
                    self._audio(file.read_bytes())
                else:
                    self._send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "text/plain; charset=utf-8")
            elif route == "export":
                file = workbench.export(params["id"], params["run"], params["file"])
                self._send(200, file.read_bytes(), mimetypes.guess_type(file.name)[0] or "application/octet-stream")
            else:
                self._send_error(404, "接口不存在")

        def do_GET(self):
            url = urlsplit(self.path)
            path = url.path
            try:
                if path in PAGES:
                    path = "/static/app.html"
                elif path == "/legacy":
                    path = "/static/index.html"
                if path.startswith("/api/v2/"):
                    self._v2(path[len("/api/v2/"):],
                             {key: values[0] for key, values in parse_qs(url.query).items()})
                    return
                if path.startswith("/static/"):
                    name = unquote(path[len("/static/"):])
                    if name not in STATIC_FILES:
                        self._send_error(404, "页面不存在")
                        return
                    self._send(200, assets[name],
                               mimetypes.guess_type(name)[0] or "application/octet-stream")
                    return
                if path == "/api/experiments" or path.startswith("/api/experiments/"):
                    from zonepick.experiments import read_archive
                    experiment_id = unquote(path[len("/api/experiments/"):]) or None
                    self._send_json(200, read_archive(workbench.archive, experiment_id)
                                    if experiment_id or (workbench.archive / "INDEX.csv").is_file() else [])
                    return
                if path == "/api/geometry/car":
                    from zonepick.simulation.car_geometry import load_car_geometry
                    self._send_json(200, load_car_geometry().to_dict())
                    return
                if path == "/api/scenarios":
                    self._send_json(200, [
                        scenario_summary(name, load_scenario(name), resolve_datasets())
                        for name in list_scenarios()
                    ])
                    return
                if path.startswith("/api/preview/"):
                    name = unquote(path[len("/api/preview/"):])
                    config = load_scenario(name)
                    self._send_json(200, {
                        "name": name,
                        "geometry": geometry_payload(config, resolve_datasets()),
                        "region": config.get("region", {}),
                    })
                    return
                if path == "/api/compare":
                    self._send_json(200, list_compare_runs(root))
                    return
                if path.startswith("/api/compare/"):
                    run_id = unquote(path[len("/api/compare/"):])
                    self._send_json(200, load_compare_run(root, run_id))
                    return
                if path.startswith("/api/runs/"):
                    run_id = unquote(path[len("/api/runs/"):])
                    if not RUN_ID_PATTERN.fullmatch(run_id):
                        self._send_error(404, "运行记录不存在")
                        return
                    directory = root / run_id
                    if not directory.is_dir():
                        self._send_error(404, "运行记录不存在")
                        return
                    scenario = read_mapping(directory / "scenario.json")
                    metrics = read_mapping(directory / "metrics.json")
                    self._send_json(200, {"run_id": run_id, "scenario": scenario, "metrics": metrics})
                    return
                if path.startswith("/api/audio/"):
                    parts = [unquote(part) for part in path[len("/api/audio/"):].split("/")]
                    if (len(parts) != 2 or not SAFE_NAME_PATTERN.fullmatch(parts[0])
                            or not WAV_NAME_PATTERN.fullmatch(parts[1])):
                        self._send_error(404, "音频不存在")
                        return
                    audio = None
                    for parent in _compare_dirs(root):
                        candidate = parent / parts[0] / parts[1]
                        if candidate.is_file() and candidate.resolve().is_relative_to(parent.resolve()):
                            audio = candidate
                            break
                    if audio is None:
                        self._send_error(404, "音频不存在")
                        return
                    self._audio(audio.read_bytes())
                    return
                self._send_error(404, "接口不存在")
            except (BrokenPipeError, ConnectionResetError):
                return
            except FileNotFoundError as error:
                self._send_error(404, error)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                self._send_error(400, error)
            except Exception:  # 未预期异常不把内部细节暴露给浏览器
                self._send_error(500, "服务内部错误")

        def _local_action(self, path):
            from ipaddress import ip_address
            host = self.headers.get("Host", "")
            hostname = urlsplit("//" + host).hostname
            origin = self.headers.get("Origin")
            if (hostname not in ("127.0.0.1", "localhost", "::1")
                    or not ip_address(self.client_address[0]).is_loopback
                    or origin is not None and origin not in ("http://" + host, "https://" + host)
                    or self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")):
                raise ValueError("训练与存储操作仅允许本机工作台访问")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("请求需要 application/json")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("无效请求体")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("请求体须为 JSON 对象")
            jobs, results = workbench.jobs, workbench.results
            from zonepick.workbench.actions import cancel_pending, start

            background = data.pop("background", False)
            attachment_args = lambda: [data["id"], data["options"], data.get("scene", "val-000000")]
            from zonepick.workbench.groups import Groups
            from zonepick.workbench.workflows import Workflows

            from zonepick.workbench.evaluation_profiles import Collections, Protocols, classical_preview, preview, restore_collection, scene_labels

            from zonepick.workbench.inference_variants import Variants, options as inference_options

            def evaluation_preview():
                data["workflow"] = data.get("workflow") or "regular"
                result = classical_preview(jobs, data) if data.get("classical") else preview(jobs, data)
                if data.get("include_scenes") and result["controls"]:
                    result["scenes"] = scene_labels(jobs, result["controls"])
                return result

            def analysis(save=False):
                from zonepick.workbench import statistics_lab
                return (statistics_lab.mutate if save else statistics_lab.analyze)(workbench, data)

            def start_batch():
                data["workflow"] = data.get("workflow") or "regular"
                resolved = preview(jobs, data)
                if not resolved["can_submit"] or data.get("preview_digest") != resolved["preview_digest"]:
                    raise ValueError("请核验当前方案并重新预览")
                return start(workbench, "evaluation-batch", data)

            def start_classical():
                expected = data.get("preview_digest")
                if expected and classical_preview(jobs, data)["preview_digest"] != expected:
                    raise ValueError("评测条件已变化，请重新预览")
                return jobs.evaluate_classical(data["id"], data["dataset"], data["mic"], data["limit"])

            def queue_action():
                action = data["action"]
                if action == "settings":
                    return jobs.queue.set_concurrency(data["concurrency"])
                if action == "dispatch":
                    jobs.queue.arm()
                    return jobs.queue.status()
                return jobs.queue.edit(data["id"], action)

            from zonepick.workbench.calibrations import preview as calibration_preview

            def explore(action):
                from zonepick.workbench.scene_lab import SceneLab

                lab = SceneLab(workbench)
                if action == "save":
                    return lab.save(data)
                plan = lab.resolve(data)
                if action == "preview":
                    return plan
                return start(workbench, "scene-lab", {"plan":plan, "roots":{key:str(Path(value).resolve()) for key,value in lab.roots.items()}})

            actions = {
                "scene-lab-preview": lambda: explore("preview"),
                "scene-lab-save": lambda: explore("save"),
                "scene-lab-run": lambda: explore("run"),
                "calibration-preview": lambda: calibration_preview(jobs, data),
                "evaluation-analysis": analysis,
                "evaluation-analysis-state": lambda: analysis(True),
                "evaluation-preview": evaluation_preview,
                "evaluation-profiles": lambda: Protocols(jobs).mutate(data),
                "evaluation-collections": lambda: (restore_collection(jobs, data["id"], data["collection"])
                                                   if data["action"] == "copy" else Collections(jobs).mutate(data)),
                "evaluation-cancel": lambda: cancel_pending(workbench, data["task"]),
                "calibration-fit": lambda: start(workbench, "calibration-fit", data),
                "evaluation-edit": lambda: workbench.edit_evaluation(data),
                "research-evaluate-batch": start_batch,
                "inference-variants": lambda: (Variants(jobs).register(data) if data.get("model")
                                               else Variants(jobs).list(data["id"])),
                "research-model-comparison": lambda: workbench.model_comparison(data),
                "model-pin": lambda: workbench.results.pin_model(data),
                "research-groups": lambda: Groups(jobs).mutate(data),
                "research-workflows": lambda: Workflows(workbench).mutate(data),
                "research-edit": lambda: jobs.research().mutate(data),
                "research-evaluate": start_classical,
                "training-plan": lambda: jobs.preview(data),
                "training-start": lambda: jobs.start(data, enqueue=data.pop("enqueue", False) is True),
                "training-queue": queue_action,
                "training-stop": lambda: jobs.stop(data["id"]),
                "training-preset": lambda: jobs.preset(data["name"], data["config"]),
                "training-evaluate": lambda: jobs.evaluate(data["id"], data["limit"], data.get("perceptual", False)),
                "experiment-evaluate": lambda: jobs.evaluate_experiment(
                    data["id"], data["stage"], data["role"], data["split"], data["start"], data["limit"],
                    data["metrics"], data.get("force", False), data.get("sha256"), data.get("checkpoint"),
                    **inference_options(jobs, data["id"], data)),
                "training-attachments": lambda: start(workbench, "attachments", attachment_args()) if background else results.add_attachments(*attachment_args()),
                "training-save-preview": lambda: results.preview(data["id"], data["options"]),
                "training-save": lambda: start(workbench, "save", data) if background else results.save(data["id"], **{k: v for k, v in data.items() if k != "id"}),
                "training-republish": lambda: workbench.jobs.retry_publication(data["id"]),
                "training-invalidation": lambda: results.set_run_invalidation(
                    data["id"], data["invalidated"], data.get("reason", "")),
                "training-discard": lambda: results.discard(data["id"], data.get("confirm")),
                "storage-cache": lambda: results.cleanup(data.get("days", 7), data.get("gib", 5), data.get("expected")),
                "storage-checkpoints": lambda: results.historical_checkpoints(data.get("expected")),
            }
            if path not in actions:
                self._send_error(404, "接口不存在")
            else:
                self._send_json(200, actions[path]())

        def do_POST(self):
            path = urlsplit(self.path).path
            if (path in ("/api/v2/experiment-evaluate", "/api/v2/model-pin", "/api/v2/evaluation-edit", "/api/v2/inference-variants")
                    or path.startswith(("/api/v2/training-", "/api/v2/storage-", "/api/v2/research-", "/api/v2/evaluation-", "/api/v2/calibration-", "/api/v2/scene-lab-"))):
                try:
                    self._local_action(path.rsplit("/", 1)[-1])
                except (BrokenPipeError, ConnectionResetError):
                    return
                except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
                    self._send_error(400, error)
                return
            if path == "/api/scenarios/custom":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 1024 * 1024:
                        raise ValueError("请求体须为不超过 1 MiB 的 JSON")
                    payload = json.loads(self.rfile.read(length))
                    name, config = parse_custom_scenario(payload)
                    save_custom_scenario(name, config)
                    self._send_json(201, {
                        "name": name,
                        "label": config.get("label"),
                        "summary": scenario_summary(name, config, resolve_datasets()),
                    })
                except (OSError, ValueError, TypeError, KeyError, RuntimeError, json.JSONDecodeError) as error:
                    self._send_error(400, error)
                except Exception:
                    self._send_error(500, "服务内部错误")
                return
            if path == "/api/v2/scene":
                try:
                    if self.headers.get_content_type() != "application/json":
                        raise ValueError("请求需要 application/json")
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 4096:
                        raise ValueError("无效请求体")
                    data = json.loads(self.rfile.read(length))
                    args = [data["dataset"], data["split"], data["scene"], int(data["mic"]),
                            data["algorithm"], data.get("checkpoint", "")]
                    args.extend((data.get("sha256"), data.get("output_mode", "deployment"), data.get("calibration_id")))
                    if data.get("background"):
                        from zonepick.workbench.actions import start
                        self._send_json(200, start(workbench, "scene", args))
                    else:
                        self._send_json(200, workbench.scene(*args, render=True))
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                    self._send_error(400, error)
                return
            if path != "/api/runs":
                self._send_error(404, "接口不存在")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1024 * 1024:
                    raise ValueError("请求体须为不超过 1 MiB 的 JSON")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("请求体须为 JSON 对象")
                scenario_name = payload.get("scenario")
                config = load_scenario(scenario_name)
                config["region"] = parse_region(payload.get("region"))
                directory, scores = run(config, resolve_datasets(), root)
                self._send_json(201, {
                    "run_id": directory.name,
                    "metrics": scores,
                })
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, json.JSONDecodeError) as error:
                self._send_error(400, error)
            except Exception:
                self._send_error(500, "服务内部错误")

    return ZonePickHandler


def serve(host=None, port=None, output_root=None):
    """通过统一入口启动或复用 Web，保持 serve 子命令的 Web-only 行为。"""
    from zonepick.application.launch import main

    argv = ["--no-tensorboard"]
    if host is not None:
        argv.extend(("--host", host))
    if port is not None:
        argv.extend(("--port", str(port)))
    return main(PROJECT_ROOT, argv, output_root=output_root)
