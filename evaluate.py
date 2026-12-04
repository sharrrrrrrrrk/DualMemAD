import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_records
from .engine import load_adaptation
from .evaluation import evaluate
from .runtime import load_config, model_from_config, resolve_device, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoints", required=True, nargs="+")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output")
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    _, test, category_names = load_records(config)
    device = resolve_device(args.device)
    runs, aggregate_rows = [], []
    comparison = None
    for index, value in enumerate(args.checkpoints):
        path = Path(value)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["categories"] != list(category_names):
            raise ValueError("Dataset category order differs from the checkpoint")
        metadata = checkpoint.get("metadata", {})
        if metadata.get("dataset", config["dataset"]) != config["dataset"]:
            raise ValueError("Dataset differs from the adaptation checkpoint")
        signature = (checkpoint["config"], metadata.get("shot"), metadata.get("support_manifest"))
        if comparison is not None and comparison != signature:
            raise ValueError("Aggregate only runs with the same model configuration, shot budget, and support set")
        comparison = signature
        model = model_from_config(config, category_names, checkpoint["config"]).to(device)
        load_adaptation(model, path)
        directory = Path(args.output) / f"run_{index}" if args.output else path.parent / "evaluation"
        metrics, predictions = evaluate(
            model,
            test,
            batch_size=args.batch_size,
            workers=args.workers,
            with_pixels=config.get("pixel_metrics", not config.get("medical", False)),
            visualization_dir=directory / "maps" if args.visualize else None,
        )
        result = dict(checkpoint=str(path.resolve()), metadata=metadata, **metrics)
        write_json(directory / "metrics.json", result)
        write_csv(directory / "predictions.csv", predictions)
        write_csv(directory / "per_category.csv", [dict(category=name, **scores) for name, scores in metrics["per_category"].items()])
        runs.append(result)
        aggregate_rows.append(dict(checkpoint=str(path.resolve()), **metrics["overall"]))
        print(json.dumps(result["overall"]), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(runs) > 1:
        summary = {}
        for name in runs[0]["overall"]:
            values = [run["overall"][name] for run in runs]
            summary[name] = None if any(value is None for value in values) else dict(mean=float(np.mean(values)), std=float(np.std(values)))
        output = Path(args.output) if args.output else Path(args.checkpoints[0]).parent.parent / "aggregate"
        write_json(output / "summary.json", dict(runs=runs, aggregate=summary))
        write_csv(output / "runs.csv", aggregate_rows)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
