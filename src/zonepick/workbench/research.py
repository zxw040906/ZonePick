"""科研说明与展示编号。原始归档继续使用内部实验编号。"""
from datetime import datetime
from zoneinfo import ZoneInfo

from zonepick.datasets.generate import dump
from zonepick.experiments import read_archive
from zonepick.workbench.jobs import lock, read

ROUTES = {"traditional": "传统信号处理", "hybrid": "信号处理与深度学习融合", "neural": "纯深度学习"}
FIELDS = ("title", "question", "purpose", "hypothesis", "principle", "design", "procedure",
          "analysis", "conclusion", "next_steps", "note")
STATES = {"planned", "running", "completed", "paused", "invalidated"}


class Research:
    def __init__(self, jobs):
        self.jobs = jobs
        self.seed = jobs.archive / "catalog.json"
        self.store = jobs.root / ".research.json"

    def state(self):
        seed = read(self.seed) if self.seed.is_file() else {"records": {}, "tags": {}}
        state = read(self.store) if self.store.is_file() else {"records": {}, "revisions": {}}
        # 本地编辑和保留号优先；新发布的目录项不能抢占本地计划、回收和已清空项的编号。
        local = state["records"]
        records = seed["records"] | local
        occupied = {record["number"] for record in local.values()}
        highest = max((int(row["number"][4:]) for row in records.values()), default=0)
        tags = state.get("tags", seed["tags"])
        for key, record in seed["records"].items():
            previous = local.get(key)
            if previous is not None:
                # 旧版编辑别的实验时，也会把缺目录的自动占位行写入本地。
                # 仅替换未经编辑的原样占位；展示号已被其他项占用时保留原号。
                if not (previous.get("revision") == 0 and previous.get("title") == "research"
                        and previous.get("status") == "completed" and not previous.get("tags")
                        and not previous.get("route")
                        and set(previous) == {"number", "title", "route", "tags", "status", "revision"}):
                    continue
            number = record["number"]
            if number in occupied:
                if previous is not None:
                    number = previous["number"]
                else:
                    highest += 1
                    number = f"EXP-{highest:04d}"
            occupied.add(number)
            # 已由用户移除的标签不回填；避免新种子引用未知标签导致无法编辑。
            records[key] = dict(record, number=number, tags=[tag for tag in record.get("tags", []) if tag in tags])
        return dict(state, records=records, tags=tags)

    def entries(self, *, trash=False):
        state = self.state()
        archived = read_archive(self.jobs.archive) if (self.jobs.archive / "INDEX.csv").exists() else []
        rows = {row["experiment_id"]: row for row in archived if row["visibility"] == "research"}
        reserved = max((int(record["number"][4:]) for record in state["records"].values()), default=0)
        for key, row in rows.items():
            if key not in state["records"]:
                reserved += 1
                state["records"][key] = dict(number=f"EXP-{reserved:04d}", title=row["name"],
                                             status=row["status"], tags=[], route="", revision=0)
        result = []
        for key, record in state["records"].items():
            if record.get("purged_at") or bool(record.get("deleted_at")) != trash:
                continue
            plan = record.get("plan", {})
            defaults = dict(experiment_id=key, name=key.lower(), visibility="research", category="neural",
                            dataset_version=plan.get("dataset", ""), algorithm=plan.get("model_name", ""),
                            mic_counts=str(plan.get("mic_count", "")), evaluation_protocol="", date=record.get("created_at", "")[:10])
            result.append(defaults | rows.get(key, {}) | record | {"managed": key in state.get("managed", [])})
        return sorted(result, key=lambda row: row["number"])

    def get(self, identifier, *, include_deleted=False):
        return next((row for row in self.entries() + (self.entries(trash=True) if include_deleted else [])
                     if row["experiment_id"] == identifier), None)

    def mutate(self, data):
        action = data["action"]
        with lock(self.jobs.root / ".jobs.lock"):
            state = self.state()
            records = state["records"]
            known = self.entries() + self.entries(trash=True)
            for row in known:
                records.setdefault(row["experiment_id"], {
                    key: row[key] for key in ("number", "title", "route", "tags", "status", "revision")
                })
            identifier = data.get("id")
            now = datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat()
            if action == "tag-order":
                order = data["order"]
                if not isinstance(order, list) or len(order) != len(state["tags"]) or set(order) != set(state["tags"]):
                    raise ValueError("无效的标签顺序")
                state["tags"] = {key: state["tags"][key] for key in order}
                dump(self.store, state)
                return {"tags": state["tags"]}
            if action == "tag":
                from uuid import uuid4

                key = identifier or uuid4().hex
                tags = state["tags"]
                if identifier and key not in tags:
                    raise ValueError("标签不存在")
                name = data.get("name", "").strip()
                if name:
                    if len(name) > 48 or any(value == name for old, value in tags.items() if old != key):
                        raise ValueError("标签名称重复或过长")
                    tags[key] = name
                else:
                    if any(key in item.get("tags", []) for item in self.entries() + self.entries(trash=True)):
                        raise ValueError("请先移除实验中的标签关联")
                    del tags[key]
                if "order" in data:
                    order = data["order"]
                    if len(order) != len(tags) or set(order) != set(tags):
                        raise ValueError("无效的标签顺序")
                    state["tags"] = {item: tags[item] for item in order}
                dump(self.store, state)
                return {"tags": state["tags"]}
            previous = self.get(identifier, include_deleted=True) if identifier else None
            if action in ("create", "copy"):
                if action == "copy" and not previous:
                    raise ValueError("实验不存在")
                managed = state.setdefault("managed", [])
                floor = max((int(item["number"][4:]) for item in records.values()), default=0)
                number = f"EXP-{floor + 1:04d}"
                from uuid import uuid4

                identifier = f"R-{uuid4().hex}"
                managed.append(identifier)
                record = {key: previous[key] for key in (*FIELDS, "route", "tags", "plan")
                          if action == "copy" and key in previous}
                record = {"route": "", "tags": [], **record}
                record.update(number=number, status="planned", created_at=now, revision=0)
                if action == "copy":
                    record["title"] += "（副本）"
            elif previous:
                record = records.get(identifier) or {key: previous[key] for key in ("number", "status", "title", "tags", "route", "revision")}
                if data.get("revision") != record["revision"]:
                    raise ValueError("实验已更新，请刷新后再保存")
                state["revisions"].setdefault(identifier, []).append(dict(record))
                record = dict(record)
            else:
                raise ValueError("实验不存在")
            if action in ("create", "copy", "edit"):
                values = data.get("fields", {})
                if set(values) - {*FIELDS, "tags", "route", "status", "plan"}:
                    raise ValueError("实验说明含未知字段")
                for key in FIELDS:
                    if key in values and (not isinstance(values[key], str) or len(values[key]) > 12000):
                        raise ValueError("实验说明内容无效或过长")
                record.update(values)
                if (not record.get("title", "").strip() or len(record["title"]) > 100 or "\n" in record["title"]
                        or record.get("route", "") not in ("", *ROUTES)
                        or record["status"] not in STATES):
                    raise ValueError("无效实验名称、路线或状态")
                tags = record.get("tags", [])
                if not isinstance(tags, list) or any(not isinstance(tag, str) or tag not in state["tags"] for tag in tags):
                    raise ValueError("标签不存在")
                if "plan" in values:
                    from zonepick.training.config import TrainingConfig
                    plan = values["plan"]
                    if not isinstance(plan, dict) or set(plan) - {"dataset", "model_name", "mic_count"}:
                        raise ValueError("无效的实验计划")
                    if plan:
                        TrainingConfig.parse(plan)
            elif action == "link":
                run = self.jobs.get(data["run"])
                if run["kind"] != "train" or run["status"] not in ("pending", "archived"):
                    raise ValueError("请选择有完整成果的训练运行")
                links = set(record.get("linked_runs", []))
                links.add(run["run_id"])
                record["linked_runs"] = sorted(links)
            elif action == "purge":
                if not record.get("deleted_at") or data.get("confirm") != record["number"]:
                    raise ValueError("仅可明确确认永久删除回收站中的实验")
                if (previous.get("result_path") or record.get("linked_runs")
                        or any(job.get("experiment_id") == identifier for job in self.jobs.list())):
                    raise ValueError("实验仍有科研证据或运行引用，请保留在回收站")
                record = {"number": record["number"], "revision": record["revision"], "purged_at": now}
                state["revisions"].pop(identifier, None)
            elif action == "trash":
                if any(job.get("experiment_id") == identifier and job["status"] == "running" for job in self.jobs.list()):
                    raise ValueError("实验仍有运行中的任务")
                record["deleted_at"] = now
            elif action == "restore":
                record.pop("deleted_at", None)
            else:
                raise ValueError("无效操作")
            records[identifier] = dict(record, updated_at=now, revision=record["revision"] + 1)
            dump(self.store, state)
            return {"id": identifier, **records[identifier]}
