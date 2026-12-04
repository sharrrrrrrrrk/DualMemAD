import argparse
import json
from pathlib import Path

import torch

from .data import choose_support, load_records, support_tensors
from .engine import adapt, save_adaptation
from .runtime import load_config, model_from_config, resolve_device, seed_everything, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--shot", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    shot = args.shot if args.shot is not None else config.get("shot", 1)
    seeds = args.seeds if args.seeds is not None else config.get("seeds", [0, 1, 2])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Run seeds must be unique")
    train, _, category_names = load_records(config)
    output = Path(args.output or config.get("output_dir", "outputs")) / config["dataset"] / f"{shot}_shot"
    support_seed = config.get("support_seed", 42)
    support_path = output / "support.json"
    support = choose_support(train, category_names, shot, support_seed, support_path)
    support_images, support_ids = support_tensors(support, category_names)
    training = dict(config.get("training", {}))
    if args.epochs is not None:
        training["epochs"] = args.epochs
    unknown = set(training) - {"epochs", "learning_rate", "weight_decay"}
    if unknown:
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    device = resolve_device(args.device)
    for seed in seeds:
        checkpoint_path = output / f"seed_{seed}" / "final.pt"
        if checkpoint_path.exists():
            raise FileExistsError(f"Refusing to overwrite {checkpoint_path}; choose a different output directory")
    config.update(shot=shot, seeds=seeds, training=training)
    write_json(output / "config.json", config)
    for seed in seeds:
        directory = output / f"seed_{seed}"
        checkpoint_path = directory / "final.pt"
        seed_everything(seed)
        model = model_from_config(config, category_names).to(device)

        def report(record):
            print(json.dumps(dict(seed=seed, **record)), flush=True)

        history = adapt(model, support_images, support_ids, seed=seed, on_epoch=report, **training)
        metadata = dict(dataset=config["dataset"], shot=shot, seed=seed, support_seed=support_seed, support_manifest=str(support_path.resolve()))
        save_adaptation(model, checkpoint_path, metadata=metadata)
        write_csv(directory / "history.csv", history)
        write_json(directory / "run.json", metadata)
        print(str(checkpoint_path.resolve()), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
