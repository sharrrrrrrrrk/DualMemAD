import csv
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MEDICAL_DATASETS = {"chexpert", "brainmri", "busi"}


@dataclass(frozen=True)
class Sample:
    image: str
    category: str
    label: int
    mask: str = ""
    patient_id: str = ""


def image_files(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def parse_label(value):
    value = str(value).strip().lower()
    if value in {"0", "0.0", "normal", "good", "ok", "healthy", "no finding"}:
        return 0
    if value in {"1", "1.0", "-1", "-1.0", "abnormal", "anomaly", "anomalous", "defective", "ko", "benign", "malignant", "uncertain"}:
        return 1
    raise ValueError(f"Unknown anomaly label: {value}")


def absolute_path(root, value):
    path = Path(str(value).replace("\\", "/")).expanduser()
    return str((path if path.is_absolute() else Path(root) / path).resolve())


def read_json_records(path):
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    try:
        records = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(records, dict):
        if "samples" in records:
            records = records["samples"]
        else:
            records = [records]
    if not isinstance(records, list):
        raise ValueError("A sample manifest must contain a JSON array or JSONL records")
    return records


def read_manifest(path, root=None, default_category=None, default_label=None, legacy=False):
    root = Path(root) if root is not None else Path(path).resolve().parent
    samples = []
    for item in read_json_records(path):
        image = item.get("image", item.get("filename"))
        if not image:
            raise ValueError("Every sample needs an image path")
        category = default_category if legacy else item.get("category", default_category)
        if category is None:
            raise ValueError("Every sample needs a category")
        label = item.get("label", default_label)
        if label is None:
            raise ValueError("Every test sample needs an anomaly label")
        mask = item.get("mask") or ""
        base = root / "images" if legacy else root
        samples.append(Sample(
            absolute_path(base, image),
            str(category),
            parse_label(label),
            absolute_path(base, mask) if mask else "",
            str(item.get("patient_id") or ""),
        ))
    return samples


def find_mask(directory, image):
    candidates = [
        path for path in image_files(directory)
        if path.stem in {image.stem, image.stem + "_mask"}
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one mask for {image}, found {len(candidates)} in {directory}")
    return str(candidates[0].resolve())


def scan_industrial(root):
    root = Path(root)
    train, test = [], []
    for category in sorted(path for path in root.iterdir() if path.is_dir()):
        for normal_name in ("good", "ok"):
            train.extend(Sample(str(path.resolve()), category.name, 0) for path in image_files(category / "train" / normal_name))
        test_root = category / "test"
        if not test_root.is_dir():
            continue
        for defect in sorted(path for path in test_root.iterdir() if path.is_dir()):
            anomaly = int(defect.name.lower() not in {"good", "ok"})
            for image in image_files(defect):
                mask = find_mask(category / "ground_truth" / defect.name, image) if anomaly else ""
                test.append(Sample(str(image.resolve()), category.name, anomaly, mask))
    return train, test


def scan_visa(root, split_csv=None):
    root = Path(root)
    csv_path = Path(split_csv) if split_csv else root / "split_csv" / "1cls.csv"
    if not csv_path.is_file():
        if split_csv:
            raise FileNotFoundError(csv_path)
        train, test = scan_industrial(root)
        if not train or not test:
            raise FileNotFoundError("VisA requires split_csv/1cls.csv or a prepared train/test directory structure")
        return train, test
    train, test = [], []
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            split = row["split"].strip().lower()
            if split not in {"train", "test"}:
                continue
            mask = (row.get("mask") or "").strip()
            if mask.lower() in {"none", "nan"}:
                mask = ""
            record = Sample(
                absolute_path(root, row["image"]),
                row["object"].strip(),
                parse_label(row["label"]),
                absolute_path(root, mask) if mask else "",
            )
            (train if split == "train" else test).append(record)
    return train, test


def validate_records(train, test, category_names, pixel_metrics=False):
    if not train or not test:
        raise ValueError("Training-normal and test splits must both be nonempty")
    known = set(category_names)
    if not known or len(known) != len(category_names):
        raise ValueError("Category names must be nonempty and unique")
    for records in (train, test):
        identities = [os.path.normcase(str(Path(record.image).resolve())) for record in records]
        if len(set(identities)) != len(identities):
            raise ValueError("A split contains duplicate image paths")
        for record in records:
            if record.category not in known:
                raise ValueError(f"Unknown category: {record.category}")
            if not Path(record.image).is_file():
                raise FileNotFoundError(record.image)
            if record.mask and not Path(record.mask).is_file():
                raise FileNotFoundError(record.mask)
    train_paths = {os.path.normcase(record.image) for record in train}
    test_paths = {os.path.normcase(record.image) for record in test}
    if train_paths & test_paths:
        raise ValueError("Training and test images overlap")
    train_patients = {record.patient_id for record in train if record.patient_id}
    test_patients = {record.patient_id for record in test if record.patient_id}
    if train_patients & test_patients:
        raise ValueError("Training and test patient IDs overlap")
    for category in category_names:
        if not any(record.category == category and record.label == 0 for record in train):
            raise ValueError(f"No normal training references for {category}")
        if not any(record.category == category for record in test):
            raise ValueError(f"No test samples for {category}")
    if pixel_metrics and any(record.label == 1 and not record.mask for record in test):
        raise ValueError("Pixel evaluation requires masks for every anomalous test image")


def load_records(config):
    dataset = config["dataset"].lower()
    root = Path(config["data_root"]).expanduser().resolve()
    if config.get("train_manifest") and config.get("test_manifest"):
        train = read_manifest(config["train_manifest"], root, config.get("category"), 0)
        test = read_manifest(config["test_manifest"], root, config.get("category"))
    elif dataset in MEDICAL_DATASETS:
        train = read_manifest(root / "samples" / "train.json", root, dataset, 0, legacy=True)
        test = read_manifest(root / "samples" / "test.json", root, dataset, legacy=True)
    elif dataset == "visa":
        train, test = scan_visa(root, config.get("split_csv"))
    elif dataset in {"mvtec", "btad"}:
        train, test = scan_industrial(root)
    else:
        raise ValueError("Use mvtec, visa, btad, chexpert, brainmri, busi, or explicit manifests")
    train = [record for record in train if record.label == 0]
    category_names = config.get("category_names") or sorted({record.category for record in train})
    medical = config.get("medical", dataset in MEDICAL_DATASETS)
    validate_records(train, test, category_names, config.get("pixel_metrics", not medical))
    return train, test, category_names


def choose_support(train, category_names, shot, seed, path):
    if shot < 1:
        raise ValueError("Shot count must be positive")
    path = Path(path)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if payload["categories"] != list(category_names) or payload["shot"] != shot or payload["seed"] != seed:
            raise ValueError("Existing support manifest has different categories, shot count, or support seed")
        selected = [Sample(**item) for item in payload["samples"]]
        if any(record not in train for record in selected):
            raise ValueError("Existing support manifest is not a subset of the normal training split")
    else:
        generator = random.Random(seed)
        selected = []
        for category in category_names:
            pool = sorted((record for record in train if record.category == category), key=lambda record: record.image)
            if len(pool) < shot:
                raise ValueError(f"Category {category} has {len(pool)} normal references, fewer than {shot}")
            selected.extend(generator.sample(pool, shot))
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(categories=list(category_names), shot=shot, seed=seed, samples=[asdict(record) for record in selected])
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if len({record.image for record in selected}) != len(selected):
        raise ValueError("Support manifest contains duplicate references")
    if any(sum(record.category == category for record in selected) != shot for category in category_names):
        raise ValueError("Support manifest has an incorrect per-category budget")
    return selected


def load_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
        pixels = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()


class ImageDataset(Dataset):
    def __init__(self, samples, category_names):
        self.samples = list(samples)
        self.category_to_id = {name: index for index, name in enumerate(category_names)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        mask = np.zeros((224, 224), dtype=np.uint8)
        if sample.mask:
            with Image.open(sample.mask) as image:
                image = image.convert("L").resize((224, 224), Image.Resampling.NEAREST)
                mask = (np.asarray(image) > 0).astype(np.uint8)
        return {
            "image": load_image(sample.image),
            "category_id": self.category_to_id[sample.category],
            "category": sample.category,
            "label": sample.label,
            "mask": torch.from_numpy(mask.copy()),
            "mask_valid": bool(sample.mask) or sample.label == 0,
            "path": sample.image,
        }


def support_tensors(samples, category_names):
    dataset = ImageDataset(samples, category_names)
    images = torch.stack([dataset[index]["image"] for index in range(len(dataset))])
    category_ids = torch.tensor([dataset.category_to_id[record.category] for record in samples], dtype=torch.long)
    return images, category_ids
