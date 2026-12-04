import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import IMAGE_EXTENSIONS, ImageDataset, Sample
from .engine import load_adaptation, predict
from .runtime import load_config, model_from_config, resolve_device, save_prediction, write_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--images", required=True, nargs="+")
    parser.add_argument("--output", default="predictions")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    category_names = checkpoint["categories"]
    if args.category not in category_names:
        raise ValueError(f"Category must be one of {category_names}")
    paths = []
    for value in args.images:
        path = Path(value)
        if path.is_dir():
            paths.extend(sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS))
        elif path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(path)
        else:
            raise FileNotFoundError(path)
    paths = sorted({path.resolve() for path in paths})
    if not paths or args.batch_size < 1:
        raise ValueError("Provide images and a positive batch size")
    model = model_from_config(config, category_names, checkpoint["config"]).to(resolve_device(args.device))
    load_adaptation(model, args.checkpoint)
    dataset = ImageDataset([Sample(str(path), args.category, 0) for path in paths], category_names)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    rows = []
    for batch in loader:
        result = predict(model, batch["image"], batch["category_id"])
        maps = result["anomaly_map"].cpu().numpy()
        scores = result["image_score"].cpu().tolist()
        for index, path in enumerate(batch["path"]):
            raw, overlay = save_prediction(args.output, path, args.category, batch["image"][index], maps[index])
            rows.append(dict(image=path, category=args.category, score=scores[index], probability_map=raw, overlay=overlay))
    write_csv(Path(args.output) / "predictions.csv", rows)
    print(str((Path(args.output) / "predictions.csv").resolve()))


if __name__ == "__main__":
    main()
