"""Local exploratory scenes. Uses the public array and the existing renderers."""
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from uuid import uuid4

import numpy as np
import soundfile as sf

from zonepick.algorithms import get_algorithm
from zonepick.audio import speech_segment
from zonepick.datasets.development_v2 import _activity, _intervals, _render_noise
from zonepick.evaluation import si_sdr
from zonepick.evaluation.benchmark import classical_estimates
from zonepick.evaluation.incremental import file_sha
from zonepick.evaluation.metrics import amplitude_diagnostics
from zonepick.regions.car_zones import ZONE_ORDER
from zonepick.simulation import convolve, mix_sources
from zonepick.simulation.cabin_rir import RIRConfig, cabin_rir
from zonepick.simulation.car_geometry import LAYOUT_SIZES, MIC_IDS, load_car_geometry
from zonepick.workbench.jobs import LockBusy, dump, local_child, lock, read

RATE = 16000
REFERENCE = "physical-M0-reverberant-v1"
CLASSICAL = ("identity", "das", "mvdr")
SPEECH = ("librispeech", "aishell3")
NOISE = {"ambient", "driving", "ventilation", "none", "white"}
RUN_FORMAT = re.compile(r"L-[0-9a-f]{32}")
ASSET_FORMAT = re.compile(r"[0-9a-f]{32}")


def integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label}须为 {low} 至 {high} 的整数")
    return value


def number(value, low, high, label):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{label}须在 {low} 至 {high} 之间")
    return float(value)


def asset_id(row):
    return sha256((row["corpus"]+"\0"+row["path"]).encode()).hexdigest()[:32]


@lru_cache(maxsize=4)
def _index(path, modified, size):
    with path.open(encoding="utf-8") as stream:
        return {asset_id(row): row for line in stream if (row := json.loads(line))}


def _rows(project, kind):
    path = project / "data" / "index" / f"{kind}.jsonl"
    if not path.is_file():
        return {}
    stat = path.stat()
    return _index(path, stat.st_mtime_ns, stat.st_size)


def _geometry(project):
    return load_car_geometry(project / "configs/geometry/car_geometry_v0.json",
                             project / "configs/arrays/car_array_family_v0.json")


def _digest(values):
    return sha256(json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _audio_path(row, roots):
    root = roots.get(row["corpus"])
    if root is None:
        raise FileNotFoundError("索引对应的本地素材目录不可用")
    root = Path(root).resolve()
    path = (root / row["path"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError("索引对应的音频文件不可用")
    return path


def _bind_asset(row, roots):
    path = _audio_path(row, roots)
    info = sf.info(path)
    if (info.frames, info.samplerate, info.channels) != (row["frames"], row["sample_rate"], row["channels"]):
        raise ValueError("素材音频头与本地索引不一致")
    return {**row, "sha256": file_sha(path)}


def _verified_audio(row, roots):
    path = _audio_path(row, roots)
    if file_sha(path) != row["sha256"]:
        raise ValueError("素材摘要变化，请重新选择素材")
    return path


class SceneLab:
    def __init__(self, workbench, roots=None):
        self.workbench = workbench
        self.project = workbench.project
        self.root = local_child(workbench.runs.absolute(), "scene-lab")
        self.templates = local_child(self.root, "templates")
        self.runs = local_child(self.root, "runs")
        self.roots = roots if roots is not None else workbench.dataset_paths()

    def catalog(self, search=""):
        if not isinstance(search, str) or len(search) > 100:
            raise ValueError("搜索长度不可超过 100")
        query = search.casefold().strip()
        speech = _rows(self.project, "speech")
        rows = []
        for corpus in SPEECH:
            if not self.roots.get(corpus) or not Path(self.roots[corpus]).is_dir():
                continue
            for key, item in speech.items():
                if item["corpus"] != corpus or item["channels"] != 1:
                    continue
                if query and query not in item["audio_id"].casefold():
                    continue
                rows.append(dict(id=key, label=item["audio_id"], seconds=round(item["frames"]/item["sample_rate"],2)))
                if sum(row["label"].startswith(corpus+":") for row in rows) >= 20:
                    break
        noise = {row["kind"] for row in _rows(self.project, "noise").values() if row["corpus"] in self.roots}
        return {"speech": rows, "geometry":_geometry(self.project).to_dict(), "noise":sorted(noise & NOISE | {"none","white"})}

    def records(self):
        def records(root, name):
            if not root.is_dir() or root.is_symlink():
                return []
            paths = sorted(root.iterdir(), key=lambda path:path.stat(follow_symlinks=False).st_mtime, reverse=True)
            result = []
            for path in paths:
                if len(result) >= 40:
                    break
                if not RUN_FORMAT.fullmatch(path.name) or path.is_symlink():
                    continue
                try:
                    result.append(read(local_child(path,name)))
                except (OSError, ValueError):
                    continue
            return result
        return {"templates":records(self.templates,"template.json"),"runs":records(self.runs,"summary.json")}

    def _run_path(self, identifier):
        if not isinstance(identifier,str) or not RUN_FORMAT.fullmatch(identifier):
            raise ValueError("无效探索记录编号")
        return local_child(self.runs, identifier)

    def result(self, identifier):
        return read(local_child(self._run_path(identifier), "result.json"))

    def audio(self, identifier, event, kind, channel, model=None):
        path = self._run_path(identifier)
        event = integer(int(event),0,3,"场景索引")
        root = local_child(path, f"event-{event}")
        if kind == "mixture" and channel in MIC_IDS:
            name, index = "mixture.npy", MIC_IDS.index(channel)
        elif kind in ("estimate","reference") and channel in ZONE_ORDER:
            name = f"model-{integer(int(model),0,3,'模型索引')}.npy" if kind=="estimate" else "reference.npy"
            index = ZONE_ORDER.index(channel)
        else:
            raise ValueError("无效探索试听通道")
        data = np.load(local_child(root,name),allow_pickle=False,mmap_mode="r")
        output = io.BytesIO()
        sf.write(output,data[index],RATE,format="WAV",subtype="FLOAT")
        return output.getvalue()

    def prepare(self, data):
        if not isinstance(data,dict):
            raise ValueError("探索配置须为对象")
        geometry = _geometry(self.project)
        name = data.get("name","")
        experiment = data.get("experiment","")
        if not isinstance(name,str) or len(name)>80:
            raise ValueError("记录名称须为 80 字以内的文本")
        name = name.strip()
        if not isinstance(experiment,str):
            raise ValueError("关联实验标识须为文本")
        if experiment and self.workbench.jobs.research().get(experiment) is None:
            raise ValueError("探索记录所关联的实验不可用")
        if not name:
            raise ValueError("请输入探索记录名称")
        seed = integer(data.get("seed"),0,2**32-4,"随机种子")
        count = integer(data.get("batch"),1,4,"场景数")
        duration = number(data.get("seconds"),.5,4,"时长")
        samples = round(duration*RATE)
        rir = data.get("rir")
        if not isinstance(rir,dict) or rir.get("backend") not in ("free_field","shoebox"):
            raise ValueError("请选择真实仿真后端")
        rir = {"backend":rir["backend"],"absorption":number(rir.get("absorption"),0.05,1,"吸收系数"),
               "max_order":integer(rir.get("max_order"),0,6,"反射阶数")}
        scene_mic = data.get("mic")
        if type(scene_mic) is not int or scene_mic not in LAYOUT_SIZES:
            raise ValueError("不支持的阵列")
        rows = data.get("sources")
        if not isinstance(rows,list) or not 1<=len(rows)<=5:
            raise ValueError("场景须包含 1 至 5 位说话人")
        speech = _rows(self.project, "speech")
        sources, bound = [], {}
        points = set(geometry.microphones)
        for row in rows:
            if not isinstance(row,dict):
                raise ValueError("无效的说话人配置")
            key = row.get("asset")
            point = geometry.zones.check_point(row.get("position"))
            zone = geometry.zones.zone_id(point)
            if row.get("zone") != zone or point in points:
                raise ValueError("声源须在所选区域内部，且不能与其他声源或麦克风重合")
            points.add(point)
            asset = speech.get(key) if isinstance(key,str) and ASSET_FORMAT.fullmatch(key) else None
            if not asset or asset["corpus"] not in SPEECH or asset["channels"]!=1:
                raise ValueError("请选择索引中的单声道语音素材")
            if key not in bound:
                bound[key]=_bind_asset(asset,self.roots)
            sources.append({"asset":key,"label":asset["audio_id"],"zone":zone,"position":point,
                            "gain_db":number(row.get("gain_db"),-24,12,"说话人相对增益")})
        noise = data.get("noise")
        if not isinstance(noise,str) or noise not in NOISE:
            raise ValueError("不支持的噪声类型")
        snr = None if noise=="none" else number(data.get("snr_db"),-10,35,"SNR")
        noise_assets = []
        if noise not in ("none","white"):
            candidates = [(key,row) for key,row in _rows(self.project,"noise").items()
                          if row["kind"]==noise and row["corpus"] in self.roots
                          and row["frames"]>=-(-samples*row["sample_rate"]//RATE)]
            if not candidates:
                raise ValueError("本地索引没有满足时长的该类噪声")
            for i in range(count):
                rng=np.random.default_rng(seed+i)
                key,row=candidates[int(rng.integers(len(candidates)))]
                if key not in bound:
                    bound[key]=_bind_asset(row,self.roots)
                noise_assets.append(key)
        requested = data.get("models")
        if not isinstance(requested,list) or not 1<=len(requested)<=4:
            raise ValueError("请选择 1 至 4 个模型")
        available = None
        models = []
        for row in requested:
            if not isinstance(row,dict):
                raise ValueError("无效的模型配置")
            mic = row.get("mic",scene_mic)
            if type(mic) is not int or mic not in LAYOUT_SIZES:
                raise ValueError("不支持的模型阵列")
            algorithm, checkpoint = row.get("algorithm"),row.get("checkpoint")
            channel=geometry.layout(mic)
            native=channel.channel_ids[channel.reference_channel]
            model = {"algorithm":algorithm,"mic":mic,"channel_ids":channel.channel_ids,
                     "baseline_native_channel":native,"baseline_reference_channel":"M0"}
            if checkpoint and not isinstance(checkpoint,str):
                raise ValueError("无效的检查点身份")
            if checkpoint:
                if available is None:
                    available={c["id"]:c for c in self.workbench.models() if c["exists"] and not c.get("integrity_error") and not c.get("invalidation")}
                chosen=available.get(checkpoint)
                if not chosen or chosen["model"]!=algorithm or chosen["mic_count"]!=mic or row.get("sha256")!=chosen["sha256"]:
                    raise ValueError("检查点、模型、阵列或文件摘要不匹配")
                model.update(checkpoint=checkpoint,sha256=chosen["sha256"],step=chosen.get("step"),source=chosen.get("experiment_number"))
            elif algorithm not in CLASSICAL:
                raise ValueError("请选择实际模型及检查点")
            if model in models:
                raise ValueError("模型及阵列组合须唯一")
            models.append(model)
        spec = {"name":name,"experiment":experiment,"seed":seed,"batch":count,"seconds":duration,"mic":scene_mic,
                "rir":rir,"sources":sources,"noise":noise,"snr_db":snr,"models":models}
        return {"spec":spec,"assets":bound,"noise_assets":noise_assets,
                "geometry_digest":_digest(geometry.to_dict()),"reference":REFERENCE}

    def save(self, data):
        plan=self.prepare(data)
        identifier="L-"+uuid4().hex
        path=local_child(self.templates,identifier)
        path.mkdir(parents=True)
        record={"id":identifier,"plan":plan,"name":plan["spec"]["name"]}
        dump(local_child(path,"template.json"),record)
        return record

    def resolve(self, data):
        identifier=data.get("template")
        if identifier:
            if not isinstance(identifier,str) or not RUN_FORMAT.fullmatch(identifier):
                raise ValueError("无效的模板编号")
            template=read(local_child(local_child(self.templates,identifier),"template.json"))
            saved=template["plan"]
            if _digest(self.prepare(saved["spec"]))!=_digest(saved):
                raise ValueError("模板依赖的素材、几何或检查点有变化")
            return saved
        return self.prepare(data)

    def execute(self, plan, progress):
        geometry=_geometry(self.project)
        if _digest(geometry.to_dict())!=plan["geometry_digest"]:
            raise ValueError("车厢配置已变化，请重新预览")
        spec=plan["spec"]
        identifier="L-"+uuid4().hex
        path=self._run_path(identifier)
        created=datetime.now(timezone.utc).isoformat()
        summary={"id":identifier,"name":spec["name"],"experiment":spec["experiment"],"created":created,
                 "batch":spec["batch"],"status":"running"}
        try:
            with lock(self.root/"cpu.lock",blocking=False):
                path.mkdir(parents=True)
                dump(path/"summary.json",summary)
                dump(path/"plan.json",plan)
                try:
                    simulate=_Simulation(geometry,plan,self.roots)
                    predictors=[]
                    for model in spec["models"]:
                        try:
                            predictors.append((_predictor(model,self.project,geometry),None))
                        except (FileNotFoundError,ValueError,RuntimeError) as error:
                            predictors.append((None,str(error)))
                    events=[]
                    failures=0
                    for i in range(spec["batch"]):
                        progress(i,spec["batch"])
                        event_dir=local_child(path,f"event-{i}")
                        event_dir.mkdir()
                        event=simulate.event(i,event_dir)
                        event["models"]=[]
                        for k,(model,(run,unavailable)) in enumerate(zip(spec["models"],predictors)):
                            try:
                                if unavailable is not None:
                                    raise ValueError(unavailable)
                                output, scores=run(event["mixture"],event["reference"])
                                np.save(event_dir/f"model-{k}.npy",output,allow_pickle=False)
                                event["models"].append({"model":model,"zones":scores})
                            except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as error:
                                event["models"].append({"model":model,"failure":str(error)})
                                failures+=1
                        events.append({k:v for k,v in event.items() if k not in ("mixture","reference")})
                    summary.update(status="completed",failed_outputs=failures)
                    dump(path/"result.json",{**summary,"plan":plan,"geometry":geometry.to_dict(),"events":events})
                except Exception as error:
                    summary.update(status="failed",error=str(error))
                    raise
                finally:
                    dump(path/"summary.json",summary)
        except LockBusy as error:
            raise ValueError("已有探索性 CPU 任务在运行") from error
        return summary


class _Simulation:
    def __init__(self, geometry, plan, roots):
        self.geometry=geometry
        self.plan=plan
        self.spec=plan["spec"]
        self.paths={key:_verified_audio(row,roots) for key,row in plan["assets"].items()}
        self.samples=round(RATE*self.spec["seconds"])
        self.noise_position=(geometry.zones.dimensions[0]*.23,geometry.zones.dimensions[1]*.41,
                             geometry.zones.dimensions[2]*.62)
        self.positions=[row["position"] for row in self.spec["sources"]]
        if self.spec["noise"]!="none":
            self.positions.append(self.noise_position)

    def event(self,index,directory):
        spec,plan=self.spec,self.plan
        seed=spec["seed"]+index
        rng=np.random.default_rng(seed)
        config=RIRConfig(**spec["rir"],seed=seed)
        rir=cabin_rir(self.geometry,self.positions,config)
        voices, speakers = [], []
        for row in spec["sources"]:
            asset=plan["assets"][row["asset"]]
            frames=asset["frames"]*RATE//asset["sample_rate"]
            offset=int(rng.integers(max(1,frames-self.samples+1)))
            samples=speech_segment(self.paths[row["asset"]],RATE,self.samples,offset)
            if not np.any(samples):
                raise ValueError("选中的语音片段没有信号")
            voices.append(samples)
            speakers.append({**row,"offset_samples":offset,"active_intervals":_intervals(_activity(samples),self.samples)})
        mixture,components=mix_sources(voices,rir.responses[:len(voices)],[10**(p["gain_db"]/20) for p in speakers])
        reference=np.stack([components[[p["zone"]==zone for p in speakers],0].sum(axis=0) for zone in ZONE_ORDER])
        noise_record=None
        if spec["noise"]!="none":
            if spec["noise"]=="white":
                values=rng.normal(size=self.samples)
                noise_record={"kind":"white","seed":seed}
            else:
                key=plan["noise_assets"][index]
                source=plan["assets"][key]
                adjusted={**source,"path":self.paths[key].name}
                values,channel,offset=_render_noise(adjusted,{source["corpus"]:self.paths[key].parent},self.samples,rng)
                noise_record={"kind":spec["noise"],"asset":key,"channel":channel,"offset_samples":offset}
            noise=convolve(values,rir.responses[-1])
            signal_power,noise_power=np.mean(mixture[0]**2),np.mean(noise[0]**2)
            if min(signal_power,noise_power)<=0:
                raise ValueError("M0 信号或噪声功率为零")
            gain=float(np.sqrt(signal_power/noise_power/10**(spec["snr_db"]/10)))
            mixture+=noise*gain
            noise_record.update(gain=gain,position=self.noise_position,
                                measured_snr_db=float(10*np.log10(signal_power/np.mean((noise[0]*gain)**2))))
        scale=min(1,.99/max(np.max(np.abs(mixture)),1e-12))
        mixture=(mixture*scale).astype("float32")
        reference=(reference*scale).astype("float32")
        np.save(directory/"mixture.npy",mixture,allow_pickle=False)
        np.save(directory/"reference.npy",reference,allow_pickle=False)
        return {"index":index,"seed":seed,"samples":self.samples,"sample_rate":RATE,"speakers":speakers,"scale":scale,
                "noise":noise_record,"rir_id":rir.cache_id,"rir":asdict(config),"mixture":mixture,"reference":reference}


def _predictor(model,project,geometry):
    layout=geometry.layout(model["mic"])
    name=model["algorithm"]
    if model.get("checkpoint"):
        import torch
        from zonepick.training.train import load_model
        from zonepick.web.workbench import child

        directory,_,filename=model["checkpoint"].partition(".")
        network,state=load_model(child(project/"checkpoints",directory,filename),device="cpu",expected_sha256=model["sha256"])
        if state["model_config"].get("name","neural_baseline_v0")!=name or state["model_config"]["mic_count"]!=model["mic"]:
            raise ValueError("检查点结构或通道与探索阵列不一致")

        def estimate(selected):
            with torch.inference_mode():
                return network(torch.from_numpy(selected[None]))[0].numpy()
    else:
        plugin=get_algorithm(name)

        def estimate(selected):
            return classical_estimates(plugin,selected,geometry,layout,RATE)

    def predict(mixture,reference):
        selected=layout.select(mixture)
        output=estimate(selected)
        if output.shape!=reference.shape or not np.isfinite(output).all():
            raise ValueError("模型输出维度或数值无效")
        baseline=classical_estimates(get_algorithm("identity"),selected,geometry,layout,RATE)
        scores=[]
        for i,zone in enumerate(ZONE_ORDER):
            target=reference[i]
            active=bool(np.any(target))
            score=si_sdr(output[i],target) if active else None
            base=si_sdr(baseline[i],target) if active else None
            scores.append(dict(zone=zone,active=active,si_sdr_db=score,si_sdri_db=score-base if score is not None and base is not None else None,
                               residual_power=None if active else float(np.mean(output[i]**2)),
                               amplitude=amplitude_diagnostics(output[i],target,active=active)))
        return output.astype("float32"),scores
    return predict
