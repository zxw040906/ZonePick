"""Read-only weight verification and formal metric comparisons for the model library."""
from math import isfinite
from statistics import mean

import numpy as np

from zonepick.datasets.generate import digest
from zonepick.evaluation.incremental import METRICS, file_sha
from zonepick.experiments.evaluations import timing_status_for


def snapshot_role(identifier):
    filename = identifier.partition(".")[2]
    if filename in ("best.pt", "latest.pt"):
        return filename.removesuffix(".pt")
    return "snapshot" if filename.startswith("step-") else "keep"


def checked_sha(path):
    def signature():
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    try:
        before = signature()
        sha = file_sha(path)
        return sha if signature() == before else None
    except OSError:
        return None


def distribution(values):
    p10, median, p90 = np.percentile(list(values), (10, 50, 90)).tolist()
    return dict(p10=p10, median=median, p90=p90)


def assessment(archive, record, *, include_values=False):
    identity = record["identity"]
    model = identity["model"].get("name", "neural_baseline_v0")
    part = record["parts"].get(model)
    if not part:
        return None
    archived_rows = archive.rows(record, model)
    rows = [row for row in archived_rows if not row["failure"]]
    condition = {key: value for key, value in identity.items() if key not in
                 ("experiment", "stage", "weight_sha256", "model")}
    metrics = {}
    for key in ("si_sdr_db", "si_sdri_db", "empty_power", "rtf", "target_gain", "multi_sir_db", *METRICS):
        values = {(row["scene_id"], row["zone"]): row[key] for row in rows
                  if row.get(key) is not None and isfinite(row[key])}
        protocol = part.get("metric_versions", {}).get(key)
        if not protocol:
            protocol = record.get("provenance", {}).get("metric_versions", {}).get(key)
        if key == "rtf":
            timing = part["timing"]
            if timing.get("processor") in (None, "unknown", "unrecorded"):
                continue
            protocol = {key: value for key, value in timing.items() if key != "run_id"}
            values = {(row["scene_id"], ""): row["rtf"] for row in rows
                      if row["rtf"] is not None and isfinite(row["rtf"])}
        if values:
            metrics[key] = dict(value=mean(values.values()), count=len(values), **distribution(values.values()),
                                condition=digest([condition, key, protocol, sorted(values)]))
            if include_values:
                metrics[key]["samples"] = values
    output_mode = record.get("provenance", {}).get("output_mode")
    if not output_mode:
        output_mode = "fixed" if identity.get("postprocess") else None
    return dict(id=record["evaluation_id"], revision=record["revision"], split=identity["split"],
                output_mode=output_mode,
                processing={key: identity[key] for key in ("postprocess", "output_processing") if key in identity},
                scenes=len(identity["scene_ids"]), reference=identity["reference"],
                channels=identity["channel_ids"], protocol=identity["protocol"], metrics=metrics,
                timing_status=timing_status_for(part, archived_rows),
                date=record["run_id"][:10] if record["run_id"][:4].isdigit() else None)


def paired_differences(samples, coefficients):
    """Summarize a contrast on common scene/zone keys, weighting scenes equally."""
    common = set.intersection(*(set(values) for values in samples))
    by_scene = {}
    for scene, zone in sorted(common):
        by_scene.setdefault(scene, []).append(sum(weight * values[scene, zone]
                                                  for weight, values in zip(coefficients, samples)))
    differences = [mean(items) for items in by_scene.values()]
    return dict(scenes=len(differences), rows=len(common),
                excluded=[len(values) - len(common) for values in samples],
                **(distribution(differences) if differences else {}))


def paired_comparison(workbench, data):
    from zonepick.experiments.evaluations import EvaluationArchive

    metric, choices = data["metric"], data["choices"]
    if not isinstance(choices, list) or not 2 <= len(choices) <= 8:
        raise ValueError("请选择 2 到 8 个检查点")
    catalog = {(row["experiment_id"], row["id"], row["sha256"]): row
               for row in workbench.checkpoints(library=True)}
    cohorts = {}
    for choice in choices:
        owner, identifier, sha = (choice[key] for key in ("experiment", "id", "sha256"))
        if (owner, identifier, sha) not in catalog:
            raise ValueError("检查点和实验归属不匹配")
        archive = EvaluationArchive(workbench.archive, owner)
        if workbench.evaluation_metadata(owner).get(choice["evaluation"], {}).get("state", "active") != "active":
            raise ValueError("请选择当前评测记录")
        record = archive.latest(choice["evaluation"])
        if not record or record["identity"]["weight_sha256"] != sha:
            raise ValueError("正式评测与检查点不匹配")
        summary = assessment(archive, record, include_values=True)
        value = summary and summary["metrics"].get(metric)
        if value:
            cohorts.setdefault(value["condition"], []).append((identifier, value["samples"]))
    results = []
    for cohort in cohorts.values():
        if len(cohort) < 2:
            continue
        baseline, reference = cohort[0]
        for identifier, values in cohort[1:]:
            results.append(dict(baseline=baseline, checkpoint=identifier,
                                **paired_differences([reference, values], [-1, 1])))
    return results
