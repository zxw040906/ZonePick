"""ZonePick 命令行入口。"""

import argparse
import json
import os
from pathlib import Path

from zonepick.application import run
from zonepick.application.datasets import dataset_entries, dataset_paths, inspect_datasets, read_mapping


def main():
    parser = argparse.ArgumentParser(description="ZonePick 离线区域语音增强与公平评测工作台")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("datasets", help="抽查数据目录与实际格式")
    task = commands.add_parser("run", help="运行场景和几何 DAS（原 CLI 行为不变）")
    web = commands.add_parser("serve", help="启动本地网页可视化")
    bench = commands.add_parser("compare", help="公平对比多个算法（同一输入、统一评分）")
    split_cmd = commands.add_parser("split", help="生成参数化 train/val/test 冻结划分 manifest")
    for command in (check, task, bench):
        command.add_argument("--datasets", help="数据路径配置，默认读取 configs/local/datasets.yaml")
    task.add_argument("--config", required=True, help="场景 JSON")
    web.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    web.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    web.add_argument("--output-root", help="运行产物根目录，默认 runs/")
    bench.add_argument("--config", required=True, help="场景 JSON")
    bench.add_argument("--algorithms", nargs="+", default=["das"],
                       help="待对比算法名（identity 自动作为基线）")
    bench.add_argument("--noise", action="store_true", help="启用多类型真实噪声注入")
    bench.add_argument("--noise-config", help="噪声配置 JSON（可选，覆盖默认）")
    bench.add_argument("--output-root", help="对比产物根目录，默认 runs/compare/")
    split_cmd.add_argument("--root", required=True, help="数据根目录（FLAC/scenario 源）")
    split_cmd.add_argument("--output", required=True, help="manifest 输出路径（JSON）")
    split_cmd.add_argument("--train-ratio", type=float, default=0.70)
    split_cmd.add_argument("--val-ratio", type=float, default=0.15)
    split_cmd.add_argument("--test-ratio", type=float, default=0.15)
    split_cmd.add_argument("--seed", type=int, default=42)
    split_cmd.add_argument("--strategy", default="group", choices=["group", "file"])
    split_cmd.add_argument("--corpus", choices=["librispeech", "aishell3"], default="librispeech")
    split_cmd.add_argument("--official", action="store_true", help="使用 LibriSpeech 官方 clean 划分")
    resources = commands.add_parser("index-resources", help="索引本地 Benchmark 资源")
    resources.add_argument("--datasets")
    resources.add_argument("--output", default="data/index")
    generation = commands.add_parser("generate", help="生成或续生成四区开发数据")
    generation.add_argument("--datasets")
    generation.add_argument("--index", default="data/index")
    generation.add_argument("--output", required=True)
    generation.add_argument("--version")
    generation.add_argument("--config")
    generation.add_argument("--frozen-split")
    generation.add_argument("--frozen-hash")
    generation.add_argument("--counts", type=int, nargs=3, metavar=("TRAIN", "VAL", "TEST"))
    generation.add_argument("--seed", type=int)
    generation.add_argument("--seconds", type=float, default=6.)
    generation.add_argument("--workers", type=int)
    generation.add_argument("--shard-size", type=int)
    generation.add_argument("--compression", choices=["lzf", "gzip"])
    generation.add_argument("--dry-run", action="store_true")
    evaluation = commands.add_parser("evaluate", help="按固定四区参考批量测评")
    evaluation.add_argument("dataset")
    evaluation.add_argument("--split", choices=["train", "val", "test"], default="test")
    evaluation.add_argument("--workers", type=int, default=1)
    evaluation.add_argument("--mic-counts", type=int, nargs="+", choices=[8, 6, 4, 3, 2], default=[8, 6, 4, 3, 2])
    evaluation.add_argument("--limit", type=int)
    evaluation.add_argument("--checkpoint")
    evaluation.add_argument("--perceptual", action="store_true")
    evaluation.add_argument("--native-m9", action="store_true")
    training = commands.add_parser("train", help="用开发数据验证四区神经网络训练")
    from zonepick.training.config import add_train_arguments
    add_train_arguments(training)
    managed = commands.add_parser("train-config", help="用 JSON 配置启动工作台训练任务")
    managed.add_argument("config", type=Path)
    commands.add_parser("geometry", help="导出暂定四区车厢和阵列几何")
    archive = commands.add_parser("experiment", help="校验并归档公开实验结果")
    operations = archive.add_subparsers(dest="operation", required=True)
    seal = operations.add_parser("seal")
    seal.add_argument("run", type=Path)
    publish = operations.add_parser("export")
    publish.add_argument("run")
    publish.add_argument("--root", default="experiments")
    publish.add_argument("--category", required=True)
    publish.add_argument("--slug", required=True)
    publish.add_argument("--note")
    publish.add_argument("--experiment-id")
    publish.add_argument("--figures", action="store_true")
    invalidation = operations.add_parser("invalidate")
    invalidation.add_argument("experiment_id")
    invalidation.add_argument("reason")
    invalidation.add_argument("--root", default="experiments")
    figures = operations.add_parser("figures")
    figures.add_argument("directory")
    args = parser.parse_args()
    try:
        if args.command == "datasets":
            report = inspect_datasets(dataset_entries(args.datasets))
        elif args.command == "train":
            from zonepick.training.config import TrainingConfig
            config = TrainingConfig.parse({key: value for key, value in vars(args).items() if key != "command"})
            from zonepick.training.train import train
            if config.device.startswith("cuda"):
                from zonepick.workbench import devices
                from zonepick.workbench.jobs import lock
                if int(os.environ.get("WORLD_SIZE", "1")) != 1:
                    raise ValueError("训练入口只允许单张获准 GPU")
                project = Path.cwd()
                gpu = devices.select(project, config.device)
                with lock(devices.lock_path(project, gpu), blocking=False):
                    current = devices.select(project, config.device, require_idle=True)
                    if (current["uuid"], current["bus"]) != (gpu["uuid"], gpu["bus"]):
                        raise ValueError("物理设备映射在启动前变化")
                    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu["uuid"])
                    devices.verify_mapping(gpu)
                    report = train(config.dataset, **(config.kwargs() | {"device": "cuda:0"}))
            else:
                report = train(config.dataset, **config.kwargs())
            if report is None:
                return
            from zonepick.workbench.jobs import Jobs
            project = Path.cwd()
            Jobs(project, project / "runs").record_cli_training(config, report)
        elif args.command == "train-config":
            from zonepick.workbench.jobs import Jobs
            project = Path.cwd()
            report = Jobs(project, project / "runs").start(json.loads(args.config.read_text()))
        elif args.command == "evaluate":
            from zonepick.evaluation.benchmark import evaluate
            report = evaluate(args.dataset, split=args.split, workers=args.workers,
                              mic_counts=args.mic_counts, limit=args.limit, checkpoint=args.checkpoint,
                              perceptual=args.perceptual, native=args.native_m9)
        elif args.command == "generate":
            from zonepick.datasets.generate import generate
            settings = dict(seed=42, seconds=6., workers=2, shard_size=20, compression="lzf")
            if args.config:
                settings.update(read_mapping(args.config))
            for key in ("version", "counts", "seed", "seconds", "workers", "shard_size", "compression"):
                if getattr(args, key) is not None:
                    settings[key] = getattr(args, key)
            if not {"version", "counts"} <= settings.keys():
                raise ValueError("Generation requires a version and counts")
            report = generate(dataset_paths(args.datasets), args.index, args.output, **settings,
                              dry_run=args.dry_run, frozen_split=args.frozen_split, frozen_hash=args.frozen_hash)
        elif args.command == "index-resources":
            from zonepick.datasets.index import build_index
            report = build_index(dataset_paths(args.datasets), args.output)
        elif args.command == "experiment":
            from zonepick.experiments import export_run, invalidate, seal_run

            if args.operation == "seal":
                seal_run(args.run)
                report = {"sealed": str(args.run)}
            elif args.operation == "export":
                directory = export_run(args.run, args.root, args.category, args.slug,
                                       args.note, args.experiment_id, figures=args.figures)
                report = {"experiment_directory": str(directory)}
            elif args.operation == "invalidate":
                invalidate(args.root, args.experiment_id, args.reason)
                report = {"invalidated": args.experiment_id}
            else:
                from zonepick.experiments.figures import render
                report = {"figures": [str(path) for path in render(args.directory)]}
        elif args.command == "geometry":
            from zonepick.simulation.car_geometry import load_car_geometry
            report = load_car_geometry().to_dict()
        elif args.command == "serve":
            from zonepick.web import serve
            serve(args.host, args.port, args.output_root)
            return
        elif args.command == "compare":
            from zonepick.workbench.compare import compare
            from zonepick.workbench.noise import noise_config_from_hint
            config = read_mapping(args.config)
            paths = {} if config["backend"] == "recording" else dataset_paths(args.datasets)
            noise_config = noise_config_from_hint(config.get("noise_hint"), override_enabled=args.noise)
            if args.noise_config:
                noise_config = noise_config_from_hint(read_mapping(args.noise_config), True if args.noise else None)
            directory, summary = compare(
                config, paths, args.algorithms,
                output_root=args.output_root or "runs/compare",
                noise_config=noise_config,
            )
            report = {"compare_directory": str(directory), "summary": summary}
        elif args.command == "split":
            from zonepick.workbench.splits import SplitConfig, build_aishell3_split, build_librispeech_split
            config = SplitConfig(
                train_ratio=args.train_ratio, val_ratio=args.val_ratio,
                test_ratio=args.test_ratio, seed=args.seed, strategy=args.strategy,
            )
            if args.corpus == "aishell3":
                if args.official:
                    raise ValueError("AISHELL-3 requires a speaker-disjoint custom split")
                manifest = build_aishell3_split(args.root, config)
            else:
                manifest = build_librispeech_split(args.root, config, official=args.official)
            path = manifest.write(args.output)
            report = {
                "manifest": str(path), "content_hash": manifest.content_hash,
                "counts": {name: len(manifest.paths_for(name)) for name in ("train", "val", "test")},
            }
        else:
            config = read_mapping(args.config)
            paths = {} if config["backend"] == "recording" else dataset_paths(args.datasets)
            directory, scores = run(config, paths)
            report = {"run_directory": str(directory), **scores}
    except (OSError, ValueError, TypeError, RuntimeError, KeyError) as error:
        parser.exit(2, f"ZonePick: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
