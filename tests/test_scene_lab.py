import io
import json

import numpy as np
import pytest
import soundfile as sf

from test_training_console import fixture_workbench
from zonepick.workbench.scene_lab import SceneLab, asset_id


def example(tmp_path):
    workbench=fixture_workbench(tmp_path / "project")
    root=tmp_path/"audio"
    root.mkdir()
    index=workbench.project/"data/index"
    index.mkdir()
    assets=[]
    t=np.arange(16000)/16000
    for i,frequency in enumerate((330,490)):
        name=f"source-{i}.wav"
        sf.write(root/name,.1*np.sin(2*np.pi*frequency*t),16000,subtype="FLOAT")
        row=dict(corpus="librispeech",path=name,audio_id=f"librispeech:local-{i}",frames=len(t),channels=1,sample_rate=16000)
        assets.append(row)
    (index/"speech.jsonl").write_text("".join(json.dumps(item)+"\n" for item in assets))
    lab=SceneLab(workbench,{"librispeech":root})
    request={"name":"CPU exploration","seed":42,"batch":2,"seconds":.5,"mic":8,
             "rir":{"backend":"free_field","absorption":.45,"max_order":4},"noise":"white","snr_db":10,
             "sources":[dict(asset=asset_id(assets[0]),zone="FL",position=[.4,.95,1.02],gain_db=-3),
                        dict(asset=asset_id(assets[1]),zone="FR",position=[1.2,.99,1.1],gain_db=1)],
             "models":[{"algorithm":"identity","mic":8},{"algorithm":"das","mic":2}]}
    return lab,request,root


def test_scene_lab_replays_templates_and_keeps_runs_isolated(tmp_path):
    lab, request, _ = example(tmp_path)
    frozen = {path: path.stat().st_mtime_ns for path in lab.workbench.scenes.rglob("*") if path.is_file()}
    assert len(lab.catalog()["speech"])==2
    plan=lab.prepare(request)
    assert not lab.root.exists()
    saved=lab.save(request)
    replay=lab.resolve({"template":saved["id"]})
    events=[]
    original=lab.execute(plan,lambda done,total:events.append((done,total)))
    repeated=lab.execute(replay,lambda _done,_total:None)
    assert original["id"]!=repeated["id"]
    assert events==[(0,2),(1,2)]
    first=lab.result(original["id"])
    second=lab.result(repeated["id"])
    assert first["events"]==second["events"]
    assert first["events"][0]["seed"]+1==first["events"][1]["seed"]
    for event in first["events"]:
        assert event["noise"]["measured_snr_db"]==pytest.approx(10)
        assert event["models"][1]["model"]["baseline_native_channel"]=="M9"
        assert event["models"][1]["model"]["baseline_reference_channel"]=="M0"
    raw=lab.audio(first["id"],0,"estimate","FL",1)
    assert raw==lab.audio(second["id"],0,"estimate","FL",1)
    signal,rate=sf.read(io.BytesIO(raw))
    assert rate==16000 and len(signal)==8000 and np.any(signal)
    assert {path:path.stat().st_mtime_ns for path in frozen}==frozen
    assert all(record["status"]=="completed" for record in lab.records()["runs"])
    assert not list(lab.workbench.archive.rglob("metadata.json"))


def test_scene_lab_rejects_changed_assets_invalid_bounds_and_unavailable_weights(tmp_path):
    lab,spec,root=example(tmp_path)
    with pytest.raises(ValueError,match="场景数"):
        lab.prepare({**spec,"batch":5})
    invalid={**spec,"sources":[{**spec["sources"][0],"position":[1.25,2.2,1.1]}]}
    with pytest.raises(ValueError,match="所选区域"):
        lab.prepare(invalid)
    with pytest.raises(ValueError,match="检查点"):
        lab.prepare({**spec,"models":[{"algorithm":"spatialnet_small","checkpoint":"missing.pt","mic":6}]})
    template=lab.save(spec)
    sf.write(root/"source-0.wav",np.ones(16000)*.5,16000,subtype="FLOAT")
    with pytest.raises(ValueError,match="模板依赖"):
        lab.resolve({"template":template["id"]})
    with pytest.raises(ValueError,match="无效探索"):
        lab.audio("../outside",0,"mixture","M0")
