"""Tests for the scene-level estimands and immutable comparison identities."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from zonepick.workbench import statistics_lab as lab


def row(scene, zone, value, **fields):
    return {"scene_id": scene, "zone": zone, "si_sdri_db": value, **fields}


def study(source, *, budget=None, initialization=None, weight=None, **conditions):
    metadata = dict(id=source, checkpoint=source + ".pt", weight_sha256=weight,
                    collections=["published"], timing={}, step=1000, first_scene="val-000000",
                    last_scene="val-000001", scene_count=2, training_budget=budget,
                    initialization=initialization, mic_count=8, layout="M0 / M1",
                    algorithm="spatialnet_small", group="G", kind="incremental",
                    model="spatialnet_small", stage="stage", output_mode="deployment")
    identity = dict(dataset="small_v2", split="val", split_hash="split",
                    shard_sha256={"val-000000": "same", "val-000001": "same-2"},
                    reference="physical-M0-reverberant-v1", alignment="representative_point_tdoa",
                    protocol="four-zone-development-v1", sample_rate=16000)
    identity.update(conditions)
    return metadata, identity, {"provenance": {}}, None


def test_descriptive_statistics_cluster_the_occupancy_imbalance():
    rows = [row("a", "FL", 1), row("b", "FL", 9), row("b", "FR", 9), row("b", "RR", 9),
            row("c", "FL", None), row("d", "FL", 100, failure="failed prediction"),
            row("e", "FL", 100, si_sdri_db_status="failed")]
    means = lab.scene_means(rows, "si_sdri_db")
    assert means == {"a": 1, "b": 9}
    outcome = lab.describe(list(means.values()))
    assert outcome == {"n": 2, "mean": 5, "median": 5, "std": pytest.approx(8 / 2**.5),
                       "p5": pytest.approx(1.4), "p95": pytest.approx(8.6), "ci95": [1., 9.]}
    assert lab.describe([9, 1]) == outcome
    assert lab.describe([4])["std"] is None
    assert lab.describe([4])["ci95"] is None


def test_pairing_intersects_scenes_and_seats_then_weights_scenes():
    current = [row("a", "FL", 5), row("b", "FL", 4), row("b", "FR", 9),
               row("b", "RL", 10), row("c", "FL", 30), row("b", "RR", 10, failure="bad")]
    baseline = [row("a", "FL", 4), row("b", "FL", 6), row("b", "FR", 3),
                row("b", "RR", 3), row("c", "FL", 7)]
    stats, pairs = lab.paired_statistics(current, baseline, "si_sdri_db", {"a", "b"})
    assert pairs == {("a", "FL"): 1, ("b", "FL"): -2, ("b", "FR"): 6}
    assert stats["mean"] == 1.5
    assert stats["n"] == 2
    assert stats["p_value"] == .5
    assert stats["rows"] == 3
    assert stats["excluded_rows"] == 2
    assert stats["win_rate"] == 1


def test_condition_verifies_shards_and_separates_formal_identity_from_training_budget():
    first = study("a", weight="checkpoint-a")
    changed = study("b", weight="checkpoint-b", shard_sha256={"val-000000": "same", "val-000001": "wrong"})
    checks, eligible, formal, tags, comparable = lab._condition(changed, first, "si_sdri_db")
    assert eligible == {"val-000000"}
    assert comparable and tags == ["published"] and not formal
    assert not checks["initialization"]["equal"]
    assert not checks["training_budget"]["equal"]
    assert not checks["shards"]["equal"]
    assert checks["shards"]["mismatch"] == 1
    assert not lab._condition(study("b", weight="checkpoint-b"), first, "si_sdri_db")[2]
    assert lab._condition(study("variant", weight="checkpoint-a"), first, "si_sdri_db")[2]
    altered_reference = study("b", weight="checkpoint-a", reference="physical-M9-reverberant-v1")
    assert lab._condition(altered_reference, first, None)[1] == set()
    altered_split = study("b", weight="checkpoint-a", split_hash="different")
    assert lab._condition(altered_split, first, None)[1] == set()


def test_timing_version_and_multiple_comparison_correction():
    first, second = study("a"), study("b")
    first[0]["timing"].update(protocol="algorithm-wall-v2", workers=1, run_id="job-a")
    second[0]["timing"].update(protocol="algorithm-wall-v2", workers=1, run_id="job-b")
    assert lab._condition(second, first, "rtf")[1] == {"val-000000", "val-000001"}
    second[0]["timing"]["workers"] = 2
    assert lab._condition(second, first, "rtf")[1] == set()
    assert lab.holm([.03, None, .01, .5, .04]) == [.09, None, .04, .5, .09]


def test_real_fields_and_joint_plot_eligibility():
    source = {"id": "a", "experiment_number": "EXP-0011"}
    enriched = lab._enrich(row("a", "FR", 3, source="a", snr_db=-0.0000003), source, {
        "sources": [{"zone": "FR", "speaker": "subject-1", "position": [0, 1, 1],
                     "activity_intervals": [[0, 10]]},
                    {"zone": "RL", "speaker": "subject-2", "activity_intervals": [[10, 15]]}],
        "occupied": ["FR", "RL"], "noise": [{"kind": "driving"}],
        "geometry": {"microphones": {"M0": [0, 1, 0]}},
    })
    assert enriched["simultaneous"] == 1
    assert enriched["speakers"] == 2
    assert enriched["source_distance"] == 1
    assert enriched["activity"] == "有目标"
    assert enriched["noise"] == ["driving"]
    assert enriched["snr_band"] == "[0, 5) dB"
    output = lab._plot_rows([enriched | {"rtf": .2}, row("a", "RR", 8, source="a", rtf=None)], {
        "metric": "si_sdri_db", "chart_x": "metric:rtf", "chart_series": "",
    })
    assert output == [{"source": "a", "scene_id": "a", "group": "", "x": .2, "y": 3., "zones": 1}]
    assert lab._crosstalk([enriched | {"coupling_FL": 0.5}]) == [{
        "source": "a", "output": "FR", "reference": "FL", "n": 1,
        "mean": .5, "median": .5, "min": .5, "max": .5,
    }]


def test_plan_and_case_state_use_local_atomic_storage(tmp_path, monkeypatch):
    research = SimpleNamespace(get=lambda owner: {"revision": 3, "hypothesis": "Study hypothesis"} if owner == "exp" else None)
    workbench = SimpleNamespace(jobs=SimpleNamespace(root=tmp_path, research=lambda: research))
    measurement = row("val-000000", "RL", -5)
    source = study("a")
    monkeypatch.setattr(lab, "_index", lambda unused: ({"a": source}, {}, []))
    monkeypatch.setattr(lab, "_rows", lambda unused: [measurement])
    plan = lab.mutate(workbench, dict(id="exp", action="save", name="Comparison", sources=["a"],
                                      chart={"type": "box"}))
    assert plan["query"]["sources"] == ["a"]
    assert plan["chart"]["type"] == "box"
    case = lab.mutate(workbench, dict(id="exp", action="case", source="a", scene_id="val-000000", zone="RL",
                                      favorite=True, marked=True, archived=False, link_hypothesis=True,
                                      note="Inspect tail"))
    assert case["hypothesis"] == {"experiment": "exp", "revision": 3, "text": "Study hypothesis"}
    assert case["favorite"] and case["marked"]
    path, state = lab._local_state(workbench)
    assert path.parent == tmp_path and state["cases"]["exp"][case["id"]] == case
    with pytest.raises(ValueError, match="不在"):
        lab.mutate(workbench, dict(id="exp", action="case", source="a", scene_id="val-000999", zone="RL"))
