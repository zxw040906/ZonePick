"""Persistent orchestration of existing training, evaluation and analysis services."""
from datetime import datetime
from time import sleep
from uuid import uuid4
from zoneinfo import ZoneInfo

from zonepick.datasets.generate import digest, dump
from zonepick.evaluation.incremental import METRICS, file_sha
from zonepick.experiments.evaluations import EvaluationArchive
from zonepick.training.config import TIMEZONE
from zonepick.workbench import actions
from zonepick.workbench.evaluation_profiles import Collections, preview
from zonepick.workbench.evaluations import available_snapshots
from zonepick.workbench.groups import Groups
from zonepick.workbench.jobs import local_child, lock, read

STAGES = ("train", "checkpoint", "evaluation", "analysis", "archive")
STAGE_LABELS = dict(train="训练与阶段归档", checkpoint="检查点核验", evaluation="正式评测", analysis="统计分析", archive="流程报告归档")
ACTIVE_JOBS = ("running", "queued", "paused")
ANALYSIS_METRICS = ("si_sdr_db", "si_sdri_db", "empty_power")


def now():
    return datetime.now(ZoneInfo(TIMEZONE)).isoformat()


class Workflows:
    def __init__(self, workbench):
        self.workbench = workbench
        self.jobs = workbench.jobs
        self.directory = self.jobs.root / ".research-workflows"

    def path(self, identifier):
        return local_child(self.directory, identifier + ".json")

    def owner(self, identifier):
        entry = self.jobs.research().get(identifier)
        if not entry or entry.get("visibility") != "research" or entry["status"] == "invalidated":
            raise ValueError("所属正式实验不可用")
        return entry

    def current_status(self, row):
        if row["status"] != "running":
            return row["status"]
        try:
            result = actions.status(self.workbench, row["worker"])
        except (OSError, KeyError, ValueError):
            return "interrupted"
        return "running" if result["status"] == "running" else "interrupted"

    def view(self, row):
        result = {key: value for key, value in row.items() if key not in ("worker_token", "worker")}
        result["status"] = self.current_status(row)
        if row.get("child"):
            try:
                job = self.jobs.get(row["child"]["id"])
                result["child"] = row["child"] | {key: job[key] for key in ("status", "waiting_reason") if key in job}
            except (OSError, ValueError):
                result["child"] = row["child"] | {"status": "unknown"}
        return result

    def records(self):
        for path in self.directory.glob("WF-*.json"):
            if not path.is_symlink():
                try:
                    yield read(path)
                except (OSError, ValueError):
                    continue

    def list(self, owner):
        return [dict(id=row["id"], name=row["name"], status=self.current_status(row))
                for row in sorted(self.records(), key=lambda row: row["created"], reverse=True)
                if row["experiment"] == owner]

    def get(self, owner, identifier):
        row = read(self.path(identifier))
        if row["experiment"] != owner:
            raise ValueError("流程与实验归属不符")
        return self.view(row)

    def tasks(self):
        for row in self.records():
            state = self.current_status(row)
            if state == "draft":
                continue
            display = {"waiting": "paused", "interrupted": "failed"}.get(state, state)
            yield dict(id=row["id"], workflow_id=row["id"], kind="research-workflow", status=display,
                       experiment_id=row["experiment"], date=row["created"], scope=row["name"],
                       group_name=" / ".join(group["name"] for group in row["groups"]),
                       progress=dict(done=STAGES.index(row["stage"])+(state == "completed"), total=len(STAGES)),
                       failure=row.get("error") or ("流程进程退出，可接回已有子任务" if state == "interrupted" else None))

    def log(self, identifier):
        row = read(self.path(identifier))
        return {"text": "\n".join(f'{event["at"]} {event["text"]}' for event in row["events"])}

    def create(self, data):
        owner = data["id"]
        self.owner(owner)
        name = data["name"].strip() if isinstance(data["name"], str) else ""
        group_ids, gates = data["groups"], data["confirm"]
        role, scope = data["role"], data["scope"]
        compare_mic = data.get("compare_mic", False)
        metric = data.get("metric", "si_sdri_db")
        if (not 1 <= len(name) <= 80 or not isinstance(group_ids, list) or not 1 <= len(group_ids) <= 4
                or any(not isinstance(key, str) for key in group_ids) or len(set(group_ids)) != len(group_ids)
                or not isinstance(gates, list) or any(gate not in STAGES[1:] for gate in gates)
                or role not in ("best", "latest") or not isinstance(scope, dict)
                or scope.get("split") not in ("val", "test") or type(scope.get("start")) is not int
                or type(scope.get("limit")) is not int or scope["start"] < 0 or not 1 <= scope["limit"] <= 1000
                or not isinstance(scope.get("metrics"), list) or any(key not in METRICS for key in scope["metrics"])
                or type(compare_mic) is not bool or metric not in ANALYSIS_METRICS):
            raise ValueError("请选择有效的实验组、检查点、确认步骤与评测范围")
        choices = {group["id"]: group for group in Groups(self.jobs).list(owner) if not group["archived"]}
        training = []
        for identifier in group_ids:
            if identifier not in choices:
                raise ValueError("所选实验组不存在或已归档")
            group = choices[identifier]
            config = group["config"]
            _, info = self.jobs.dataset(config["dataset"])
            if scope["start"] + scope["limit"] > info["config"]["counts"].get(scope["split"], 0):
                raise ValueError(f'{group["name"]} 所用数据集的评测范围越界')
            plan = self.jobs.preview(config | {"experiment_id": owner, "group_id": identifier})
            training.append(dict(id=identifier, name=group["name"], config=plan["config"], planned_steps=plan["planned_steps"],
                                 array=plan["array"], parameters=plan["parameters"], checks=plan["checks"],
                                 dataset_binding=self.jobs.dataset_binding(config["dataset"])))
        if len({group["config"]["dataset"] for group in training}) > 1:
            raise ValueError("流程对照须使用同一数据版本")
        if not compare_mic and len({group["config"]["mic_count"] for group in training}) > 1:
            raise ValueError("跨麦数对照须明确声明 MIC 与通道布局为研究变量")
        if len({group["planned_steps"] for group in training}) > 1:
            raise ValueError("流程内各组须配置相同的计划步数")
        identifier = "WF-" + uuid4().hex
        row = dict(id=identifier, experiment=owner, name=name, groups=training, role=role,
                   scope={key: scope[key] for key in ("split", "start", "limit", "metrics")},
                   confirm=[key for key in STAGES if key in gates], compare_mic=compare_mic,
                   metric=metric, created=now(), status="draft", stage="train", revision=0,
                   attempts=0, training=[], checkpoints=[], evaluations=[], child=None, events=[])
        self.save(row, "保存流程计划")
        return row

    def save(self, row, event=None):
        if event:
            row["events"].append(dict(at=now(), text=event))
        row["revision"] += 1
        path = self.path(row["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        dump(path, row)

    def mutate(self, data):
        command = data["action"]
        if command == "create":
            return self.create(data)
        path = self.path(data["workflow"])
        with lock(path.with_suffix(".lock")):
            row = read(path)
            if row["experiment"] != data["id"]:
                raise ValueError("流程与实验归属不符")
            self.owner(row["experiment"])
            if data.get("revision") != row["revision"]:
                raise ValueError("流程状态已变化，请刷新")
            status = self.current_status(row)
            if command == "pause" and status == "running":
                row["status"] = "paused"
                self.save(row, "暂停提交后续步骤")
                return self.view(row)
            if (command == "repreview" and status == "failed" and row["stage"] == "evaluation"
                    and not row.get("child") and not row["evaluations"]):
                self.prepare_evaluation(row)
                row.update(status="waiting", error=None)
                self.save(row, "重新核验评测，等待确认")
                return self.view(row)
            transitions = {"start": "draft", "approve": "waiting", "resume": ("paused", "interrupted"), "retry": "failed"}
            expected = transitions.get(command, ())
            if status not in ((expected,) if isinstance(expected, str) else expected):
                raise ValueError("当前流程状态不支持此操作")
            if command == "approve" and row["stage"] == "evaluation" and data.get("preview_digest") != row["evaluation_preview"]["digest"]:
                raise ValueError("请检查本次评测预览后确认")
            if command == "retry":
                self.retry(row)
            token = uuid4().hex
            row.update(worker_token=token, status="running", error=None)
            # Slotted under the same lock as the driver. A replacement invalidates the old driver token.
            self.save(row, {"start": "显式启动流程", "approve": "确认当前步骤", "resume": "恢复流程", "retry": "重试失败步骤"}[command])
            try:
                row["worker"] = actions.start(self.workbench, "research-workflow", {"id": row["id"], "token": token})["task"]
            except OSError as error:
                row.update(status="failed", error=str(error))
            self.save(row)
            return self.view(row)

    def advance(self, row):
        completed = row["stage"]
        row.update(child=None, attempts=0)
        if completed == "archive":
            row["status"] = "completed"
        else:
            stage = STAGES[STAGES.index(completed)+1]
            row.update(stage=stage, status="waiting" if stage in row["confirm"] else "running")
        self.save(row, f"已完成{STAGE_LABELS[completed]}")

    def retry(self, row):
        child = row.get("child")
        if not child:
            return
        job = self.jobs.get(child["id"])
        if child["kind"] == "train" and job["status"] in ("pending", "publication_failed") and not job.get("invalidation"):
            row["recover_publication"] = True
        elif job["status"] not in ACTIVE_JOBS:
            row["events"].append(dict(at=now(), text=f'保留失败或中止运行 {job["run_id"]}'))
            row.update(child=None, attempts=row["attempts"]+1)

    def train(self, row):
        next_index = len(row["training"])
        if next_index == len(row["groups"]):
            self.advance(row)
            return
        group = row["groups"][next_index]
        if not row["child"]:
            payload = group["config"] | {"experiment_id": row["experiment"], "group_id": group["id"]}
            job = self.jobs.start(payload, enqueue=True, expected_group_config=group["config"],
                                  submission_key=self.key(row, next_index), expected_dataset=group["dataset_binding"])
            self.link(row, job)
            return
        job = self.jobs.get(row["child"]["id"])
        if job.get("invalidation"):
            raise ValueError("训练运行已失效")
        if job["status"] in ACTIVE_JOBS:
            if job["status"] == "queued":
                self.jobs.queue.arm()
            return
        if row.pop("recover_publication", False):
            job = self.jobs.retry_publication(job["run_id"])
        if job["status"] == "pending" and not job.get("archive_failure"):
            self.jobs.finish_stage(job["run_id"])
            job = self.jobs.get(job["run_id"])
        if job["status"] != "archived":
            raise ValueError(job.get("archive_failure") or job.get("publication_failure") or job.get("failure") or
                             "训练未完成归档")
        result = job["result"]
        if result.get("train_steps", 0) <= 0 or result.get("stop_reason") not in (None, "steps", "time_budget"):
            raise ValueError("训练提前停止，已保留该阶段，请核对后重试")
        row["training"].append(dict(group=group["id"], run_id=job["run_id"], step=result["end_step"],
                                    stop_reason=result.get("stop_reason")))
        row.update(child=None, attempts=0)
        self.save(row, f'训练已归档 {job["run_id"]}')

    def key(self, row, index):
        return f'{row["id"]}:{row["stage"]}:{index}:{row["attempts"]}'

    def link(self, row, job):
        row["child"] = dict(id=job["run_id"], kind=job["kind"])
        self.save(row, f'关联运行 {job["run_id"]}')

    def checkpoint(self, row):
        snapshots = available_snapshots(self.jobs, row["experiment"])
        selected = []
        for training in row["training"]:
            match = next((item for item in snapshots if item["stage"] == training["run_id"]
                          and item["group_id"] == training["group"] and item["role"] == row["role"]), None)
            if not match or not match["exists"] or file_sha(self.jobs.checkpoint(match["checkpoint"])) != match["sha256"]:
                raise ValueError("归档检查点缺失或摘要不一致")
            selected.append({key: match[key] for key in ("stage", "role", "checkpoint", "sha256", "group_id", "step", "dataset", "mic")})
        row["checkpoints"] = selected
        self.prepare_evaluation(row)
        self.advance(row)

    def evaluation_plan(self, row):
        variables = ["group"] + (["mic_count"] if row["compare_mic"] else [])
        request = row["scope"] | {"id": row["experiment"], "models": row["checkpoints"],
                                  "workflow": "regular", "variables": variables}
        plan = preview(self.jobs, request)
        if not plan["can_submit"] or len(plan["items"]) != len(row["checkpoints"]):
            issues = [item["error"] for item in plan["items"] if "error" in item]
            issues += [check["field"] for check in plan["checks"] if not check["allowed"]]
            raise ValueError("评测预检失败或对照对象重复 · " + "、".join(issues))
        return plan

    def prepare_evaluation(self, row):
        plan = self.evaluation_plan(row)
        row["evaluation_preview"] = dict(digest=plan["preview_digest"], controls=plan["controls"],
            items=[{key: item[key] for key in ("evaluation_id", "step", "execution", "mic_count")} for item in plan["items"]])

    def evaluation(self, row):
        job = self.jobs.get(row["child"]["id"]) if row["child"] else None
        if job and job["status"] in ACTIVE_JOBS:
            return
        plan = self.evaluation_plan(row)
        if plan["preview_digest"] != row["evaluation_preview"]["digest"]:
            raise ValueError("评测条件变化，请重新预览并确认")
        index = len(row["evaluations"])
        if index == len(plan["items"]):
            Collections(self.jobs).add(row["id"], plan, row["evaluations"])
            self.advance(row)
            return
        item = plan["items"][index]
        if not job:
            model = item["model"]
            job = self.jobs.evaluate_experiment(item["source"], model["stage"], model["role"], **plan["scope"],
                expected_sha256=model["sha256"], expected_checkpoint=model["checkpoint"],
                expected_evaluation_id=item["evaluation_id"], submission_key=self.key(row, index), **item["execution_options"])
            self.link(row, job)
            return
        if job["status"] != "archived" or job.get("evaluation_id") != item["evaluation_id"]:
            raise ValueError(job.get("failure") or "评测未生成核验通过的归档修订")
        revisions = EvaluationArchive(self.jobs.archive, item["source"]).revisions(item["evaluation_id"])
        complete = next((record for record in revisions if record["revision"] == job["result"]["revision"]), None)
        if not complete or any(set(plan["scope"]["metrics"]) - set(part["metrics"]) for part in complete["parts"].values()):
            raise ValueError("该评测修订缺少指定指标，请核对后重试")
        row["evaluations"].append(dict(run_id=job["run_id"], status=job["status"], failure=None,
            source=item["source"], evaluation_id=item["evaluation_id"], revision=job["result"]["revision"], output_mode=item["output_mode"]))
        row.update(child=None, attempts=0)
        self.save(row, f'评测已保存 {item["evaluation_id"]} / {job["result"]["revision"]}')

    def analysis(self, row):
        from zonepick.workbench import statistics_lab

        records = statistics_lab.sources(self.workbench, row["experiment"])["sources"]
        selected = []
        for result, check, group in zip(row["evaluations"], row["checkpoints"], row["groups"], strict=True):
            match = next((entry for entry in records if entry["experiment"] == result["source"]
                          and entry["record"] == result["evaluation_id"] and entry["revision"] == result["revision"]
                          and entry["weight_sha256"] == check["sha256"] and entry["algorithm"] == group["config"]["model_name"]), None)
            if not match:
                raise ValueError("分析缺少已绑定的评测修订")
            selected.append(match["id"])
        output = statistics_lab.analyze(self.workbench, dict(id=row["experiment"], sources=selected,
            baseline=selected[0] if len(selected) > 1 else None, metric=row["metric"], group="zone"))
        row["analysis"] = {key: output[key] for key in ("config", "method", "sources", "stats", "groups")}
        row["analysis"]["comparisons"] = [{key: value for key, value in result.items() if key != "listening_scenes"}
                                           for result in output["comparisons"]]
        self.advance(row)

    def report_path(self, row):
        root = EvaluationArchive(self.jobs.archive, row["experiment"]).root.parent
        return local_child(local_child(root, "workflows"), row["id"] + ".json")

    def report(self, owner, identifier):
        report = read(self.report_path({"experiment": owner, "id": identifier}))
        if report["experiment"] != owner or report["id"] != identifier:
            raise ValueError("本实验没有此流程报告")
        return report

    def reports(self, owner):
        try:
            root = EvaluationArchive(self.jobs.archive, owner).root.parent
        except FileNotFoundError:
            return []
        items = []
        for path in local_child(root, "workflows").glob("WF-*.json"):
            if path.is_symlink():
                continue
            report = self.report(owner, path.stem)
            items.append({key: report[key] for key in ("id", "date")})
        return sorted(items, key=lambda item: item["date"], reverse=True)

    def archive(self, row):
        for check in row["checkpoints"]:
            self.jobs.ensure_checkpoint_active(check["checkpoint"])
        report = {key: row[key] for key in ("id", "experiment", "training", "checkpoints", "evaluations")}
        analysis = row["analysis"]
        report["analysis"] = {key: analysis[key] for key in ("stats", "groups")}
        report["analysis"]["config"] = {key: analysis["config"][key] for key in ("sources", "metric", "group", "baseline", "filters")}
        bootstrap = analysis["method"]["bootstrap"] | {"method": "scene-percentile-bootstrap"}
        report["analysis"]["method"] = dict(unit="scene", bootstrap=bootstrap, sign_test="exact-sign-holm")
        report["analysis"]["sources"] = [{key: item[key] for key in ("id", "record", "revision", "algorithm", "weight_sha256")}
                                          for item in analysis["sources"]]
        report["analysis"]["comparisons"] = [{key: item[key] for key in ("source", "formal", "eligible_scenes", "absolute", "relative", "paired")}
                                              for item in analysis["comparisons"]]
        plan = {key: row[key] for key in ("scope", "confirm", "role", "compare_mic", "metric")}
        plan["groups"] = []
        for group in row["groups"]:
            config = dict(group["config"])
            device, _, index = config["device"].partition(":")
            config["device"] = device
            plan["groups"].append(dict(id=group["id"], config=config, dataset_binding=group["dataset_binding"],
                                       device_index=int(index) if index else None))
        report.update(version=1, date=row["created"][:10], plan=plan, plan_sha256=digest(plan), collection=row["id"],
                      evaluation_preview=row["evaluation_preview"])
        path = self.report_path(row)
        with lock(self.jobs.archive / ".archive.lock"):
            self.owner(row["experiment"])
            path.parent.mkdir(parents=True, exist_ok=True)
            EvaluationArchive.write(path, report)
        self.advance(row)

    def drive(self, identifier, token):
        path = self.path(identifier)
        while True:
            with lock(path.with_suffix(".lock")):
                row = read(path)
                if row["status"] != "running" or row["worker_token"] != token:
                    return {"experiment_id": row["experiment"], "workflow": identifier}
                try:
                    self.owner(row["experiment"])
                    getattr(self, row["stage"])(row)
                except (KeyError, OSError, ValueError, RuntimeError) as error:
                    row.update(status="failed", error=str(error))
                    self.save(row, str(error))
                    return {"experiment_id": row["experiment"], "workflow": identifier}
            sleep(1)
