import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .backbones import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    config.setdefault("medical", config.get("dataset", "").lower() in {"chexpert", "brainmri", "busi"})
    config.setdefault("pixel_metrics", not config["medical"])
    for key in ("data_root", "output_dir"):
        if key in config:
            config[key] = str(Path(config[key]).expanduser().resolve())
    for key in ("train_manifest", "test_manifest", "split_csv"):
        if config.get(key):
            config[key] = str(Path(config[key]).expanduser().resolve())
    if "weights" not in config:
        raise ValueError("Configuration requires a weights section")
    for key in ("dinov2", "reconstruction", "clip"):
        if not config["weights"].get(key):
            raise ValueError(f"Configuration requires weights.{key}")
        config["weights"][key] = str(Path(config["weights"][key]).expanduser().resolve())
    return config


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def model_from_config(config, category_names, model_options=None):
    options = dict(config.get("model", {})) if model_options is None else dict(model_options)
    options.setdefault("medical", config.get("medical", False))
    return build_model(
        category_names=category_names,
        dinov2_weights=config["weights"]["dinov2"],
        reconstruction_weights=config["weights"]["reconstruction"],
        clip_weights=config["weights"]["clip"],
        clip_torchscript=config["weights"].get("clip_torchscript", False),
        **options,
    )


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_prediction(directory, image_path, category, image, anomaly_map):
    category = "".join(character if character.isalnum() or character in "_-" else "_" for character in str(category))
    directory = Path(directory) / (category or "category")
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(str(image_path).encode("utf-8")).hexdigest()[:12]
    name = Path(image_path).stem + "_" + digest
    probability = np.clip(np.asarray(anomaly_map, dtype=np.float32), 0, 1)
    raw_path = directory / (name + "_probability.png")
    Image.fromarray(np.rint(probability * 65535).astype(np.uint16)).save(raw_path)
    heat = np.stack([
        np.clip(1.5 - np.abs(4 * probability - center), 0, 1) for center in (3, 2, 1)
    ], axis=-1)
    rgb = image.detach().cpu().permute(1, 2, 0).numpy()
    overlay = np.rint(np.clip(0.6 * rgb + 0.4 * heat, 0, 1) * 255).astype(np.uint8)
    overlay_path = directory / (name + "_overlay.png")
    Image.fromarray(overlay).save(overlay_path)
    return str(raw_path.resolve()), str(overlay_path.resolve())
