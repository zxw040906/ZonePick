"""加载本地网页和 TensorBoard 的配置，管理服务启动与退出。"""
import argparse
from contextlib import nullcontext
import errno
import hashlib
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.request import build_opener, ProxyHandler
import webbrowser


def _url(host, port):
    return f"http://{('127.0.0.1' if host == '0.0.0.0' else host)}:{port}"


def _get(url):
    try:
        with build_opener(ProxyHandler({})).open(url, timeout=1) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def _open_port(host, port):
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((host, port))
            return True
        except OSError:
            return False


def _merge(config, overlay):
    for key, value in overlay.items():
        if isinstance(config.get(key), dict) and isinstance(value, dict):
            _merge(config[key], value)
        else:
            config[key] = value


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _absolute(root, path):
    return (root / path).resolve()


def _tensorboard(root, settings):
    if not settings["enabled"]:
        return None, "已关闭"
    host, port = settings["host"], settings["port"]
    logdir = _absolute(root, settings["logdir"])
    address = _url(host, port)
    marker = root / "runs" / f".tensorboard-{port}.json"
    if not _open_port(host, port):
        try:
            registered = _read(marker)
            from zonepick.training.progress import process_started
            if (registered["logdir"] == str(logdir) and registered["started"] is not None
                    and process_started(registered["pid"]) == registered["started"]
                    and isinstance(_get(address + "/data/plugins_listing"), dict)):
                return None, f"复用 {address}"
        except (OSError, ValueError, KeyError):
            pass
        return None, f"{address} 端口已占用，Web 继续"
    if find_spec("tensorboard") is None:
        return None, "当前解释器未安装 TensorBoard"
    if not logdir.is_dir():
        return None, "日志目录不存在"
    marker.parent.mkdir(parents=True, exist_ok=True)
    with (marker.parent / f".tensorboard-{port}.log").open("ab") as stream:
        process = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--host", host,
                                    "--port", str(port), "--logdir", str(logdir)],
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    from zonepick.training.progress import process_started
    try:
        marker.write_text(json.dumps(dict(pid=process.pid, started=process_started(process.pid),
                                         logdir=str(logdir))), encoding="utf-8")
        for _ in range(28):
            if process.poll() is not None:
                return process, "启动失败，见 runs/ 下 TensorBoard 日志"
            if isinstance(_get(address + "/data/plugins_listing"), dict):
                return process, f"已启动 {address}"
            time.sleep(.25)
        return process, f"仍在初始化 {address}"
    except BaseException:
        _stop_child(process)
        raise


def _stop_child(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main(root, argv=None, *, output_root=None):
    parser = argparse.ArgumentParser(description="启动 ZonePick 科研工作台")
    parser.add_argument("--config", type=Path, help="应用配置覆盖文件")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--datasets", help="数据路径配置")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--tensorboard-port", type=int)
    parser.add_argument("--scenario", help="显式运行旧工作台场景对照")
    parser.add_argument("--algorithms", nargs="+", help="旧工作台对照算法")
    parser.add_argument("--noise", action="store_true")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--temporary", action="store_true", help="为旧对照使用独立临时目录")
    retention.add_argument("--keep", action="store_true", help="保留运行产物（默认）")
    args = parser.parse_args(argv)
    override = args.config.resolve() if args.config else root / "configs/local/app.json"
    dataset_override = str(Path(args.datasets).resolve()) if args.datasets else None
    try:
        default = root / "configs/app.json"
        config = _read(default)
        sources = [str(default)]
        if override.is_file() or args.config:
            _merge(config, _read(override))
            sources.append(str(override))
        if output_root is not None:
            config["paths"]["runs"] = output_root
        if any((args.host is not None, args.port is not None, args.tensorboard_port is not None,
                args.no_tensorboard, args.datasets, output_root is not None)):
            sources.append("命令行覆盖")
        web, tb, paths = (config[key] for key in ("web", "tensorboard", "paths"))
        for key in ("host", "port"):
            if getattr(args, key) is not None:
                web[key] = getattr(args, key)
        if args.no_tensorboard:
            tb["enabled"] = False
        if args.tensorboard_port is not None:
            tb["port"] = args.tensorboard_port

        missing = [name for name in ("numpy", "scipy", "h5py", "soundfile")
                   if find_spec(name) is None]
        if missing:
            raise ValueError(f"当前解释器缺少依赖：{', '.join(missing)}。请选择 zxw 环境")
        from zonepick.application.datasets import dataset_paths
        from zonepick.web.server import STATIC_FILES, STATIC_ROOT, build_handler

        if not all((STATIC_ROOT / name).is_file() for name in STATIC_FILES):
            raise ValueError("Web 静态资源不完整")
        os.chdir(root)
        selected = dataset_override or paths["datasets"]
        if not selected and (root / "configs/local/datasets.yaml").is_file():
            selected = root / "configs/local/datasets.yaml"
        datasets = dataset_paths(selected)
        from zonepick.workbench.cleanup import temporary_run
        scope = temporary_run(root) if args.temporary else nullcontext(_absolute(root, paths["runs"]))
        with scope as runs:
            runs.mkdir(parents=True, exist_ok=True)
            if args.scenario or args.temporary or args.algorithms or args.noise:
                from zonepick.web.server import load_scenario, resolve_noise_config
                from zonepick.workbench.compare import compare
                scenario = load_scenario(args.scenario or "free_field")
                directory, _ = compare(scenario, datasets, args.algorithms or ["das", "mvdr"],
                                       output_root=runs / "compare",
                                       noise_config=resolve_noise_config(scenario, cli_enabled=args.noise))
                print(f"旧版对照已保存：{directory.name}", flush=True)
            return _serve(root, config, datasets, runs, sources, build_handler)
    except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.CalledProcessError) as error:
        print(f"ZonePick 启动失败：{error}", file=sys.stderr)
        return 2


def _report(state, address, info):
    print(f"Web {state}：{address}/", flush=True)
    print(f"运行提交：{info['commit']} · PID：{info['pid']} · 端口：{info['port']}", flush=True)
    print(f"工作目录：{info['cwd']}", flush=True)
    print(f"配置来源：{' + '.join(info['config_sources'])}", flush=True)


def _serve(root, config, datasets, runs, sources, build_handler):
    from zonepick.web.workbench import Workbench
    from zonepick.web.server import WORKBENCH_REVISION

    web, paths = config["web"], config["paths"]
    host, port = web["host"], web["port"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    identity = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    app = Workbench(root, runs, lambda: datasets, archive=_absolute(root, paths["archive"]),
                    scenes=_absolute(root, paths["scenes"]), managed_runs=_absolute(root, paths["runs"]))
    handler = build_handler(runs, datasets=datasets, workbench=app, identity=identity,
                            commit=commit, config_sources=sources, request_logging=config["request_logging"])
    try:
        server = ThreadingHTTPServer((host, port), handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        address = _url(host, port)
        health = _get(address + "/api/v2/health")
        if not isinstance(health, dict) or health.get("service") != "ZonePick" or health.get("identity") != identity:
            raise ValueError(f"端口 {port} 已被其他服务占用：{address}") from error
        if health.get("revision") != WORKBENCH_REVISION or health.get("commit") != commit:
            raise ValueError(
                f"端口 {port} 的 ZonePick 版本不一致。"
                f"运行中 {health.get('revision', '未知')} / {health.get('commit', '未知')}，"
                f"当前 {WORKBENCH_REVISION} / {commit}。请核对活动训练、评测和队列后更新服务。"
            ) from error
        _report("已复用", address, dict(health, pid=health.get("pid", "未知"),
                                      port=health.get("port", port), cwd=health.get("cwd", str(root)),
                                      config_sources=health.get("config_sources") or ["现有服务未报告"]))
        return 0

    address = _url(host, server.server_port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    process = None
    try:
        thread.start()
        from zonepick.experiments import read_archive
        data = app.datasets()
        system = app.system()
        print(f"ZonePick 科研工作台 · Python {sys.version.split()[0]} ({sys.executable})", flush=True)
        _report("已启动", address, dict(commit=commit, pid=os.getpid(), port=server.server_port,
                                      cwd=os.getcwd(), config_sources=sources))
        print(f"资源目录可用：{sum(item['available'] for item in data['resources'])} · 生成版本：{len(data['versions'])}"
              f" · 本地索引：{'已就绪' if (root / 'data/index/inventory.json').is_file() else '未找到'}", flush=True)
        print(f"实验档案：{len(read_archive(app.archive)) if (app.archive / 'INDEX.csv').is_file() else 0} · "
              f"训练：{system['training']['run_id'] if system['training'] else '未检测到活动任务'}", flush=True)
        process, tb_state = _tensorboard(root, config["tensorboard"])
        print(f"TensorBoard：{tb_state}", flush=True)
        if config["open_browser"] and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")) and not os.getenv("SSH_CONNECTION"):
            webbrowser.open(address + "/")
        print("按 Ctrl+C 关闭本次启动的服务。", flush=True)
        stop.wait()
    finally:
        _stop_child(process)
        if thread.is_alive():
            server.shutdown()
            thread.join(timeout=5)
        server.server_close()
        for sig, original in previous.items():
            signal.signal(sig, original)
    return 0
