"""Host GPU inventory and per-project physical device authorization."""
import csv
import json
import re
import subprocess

QUERY = "index,name,uuid,pci.bus_id,memory.used,memory.total,memory.free,utilization.gpu"


def inventory(project):
    config = project / "configs/local/gpu.json"
    allowed = json.loads(config.read_text())["allowed"] if config.is_file() else []
    try:
        output = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
            text=True, timeout=8, stderr=subprocess.DEVNULL)
        rows = []
        for index, name, uuid, bus, used, total, free, util in csv.reader(output.splitlines(), skipinitialspace=True):
            index, used, total, free, util = map(int, (index, used, total, free, util))
            bus = bus.upper()
            if not re.fullmatch(r"[0-9A-F]{8}:[0-9A-F]{2}:[0-9A-F]{2}\.[0-7]", bus):
                raise ValueError("无效的 PCI 地址")
            rows.append(dict(index=index, name=name, uuid=uuid, bus=bus, used=used, total=total, free=free,
                             utilization=util, available=0 <= used <= 10 and util == 0,
                             authorized=any(item["uuid"] == uuid and item["bus"].upper() == bus for item in allowed)))
        return rows
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def select(project, device, *, require_idle=False):
    match = re.fullmatch(r"cuda:(\d+)", "cuda:0" if device == "cuda" else device)
    if not match:
        raise ValueError("请选择 CPU 或一张物理 GPU")
    gpu = next((gpu for gpu in inventory(project) if gpu["index"] == int(match[1])), None)
    if not gpu or not gpu["authorized"]:
        raise ValueError("此物理 GPU 未授权或无法验证")
    if require_idle and not gpu["available"]:
        from zonepick.workbench.gpu_queue import Waiting

        raise Waiting(f"物理 GPU {gpu['index']} 当前有负载，请等待空闲")
    return gpu


def compute_memory(gpu):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", gpu["uuid"], "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=8, stderr=subprocess.DEVNULL)
    return {int(pid): int(mib) for pid, mib in csv.reader(output.splitlines(), skipinitialspace=True)}


def compute_pids(gpu):
    return set(compute_memory(gpu))


def lock_path(project, gpu):
    domain, bus, endpoint = gpu["bus"].split(":")
    key = bus if domain == "00000000" and endpoint == "00.0" else f"{domain}-{bus}-{endpoint}"
    return project / "checkpoints" / f".gpu-{key.lower()}.lock"


def verify_mapping(gpu):
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("训练仅允许一张可见 CUDA 设备")
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid).lower().removeprefix("gpu-")
    domain, bus, endpoint = gpu["bus"].split(":")
    if (uuid != gpu["uuid"].lower().removeprefix("gpu-")
            or (props.pci_domain_id, props.pci_bus_id, props.pci_device_id) !=
            (int(domain, 16), int(bus, 16), int(endpoint.split(".")[0], 16))):
        raise ValueError("逻辑 CUDA 0 与所选物理 GPU 不符")
