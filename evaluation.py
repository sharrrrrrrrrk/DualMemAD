import numpy as np
from torch.utils.data import DataLoader

from .data import ImageDataset
from .engine import predict
from .metrics import image_metrics, pixel_metrics
from .runtime import save_prediction


def evaluate(model, samples, batch_size=16, workers=0, with_pixels=True, visualization_dir=None):
    if batch_size < 1 or workers < 0:
        raise ValueError("Invalid evaluation batch size or worker count")
    per_category = {}
    predictions = []
    all_labels, all_scores = [], []
    for category in model.category_names:
        selected = [sample for sample in samples if sample.category == category]
        if not selected:
            raise ValueError(f"No test samples for {category}")
        dataset = ImageDataset(selected, model.category_names)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
        labels, scores, masks, maps = [], [], [], []
        for batch in loader:
            result = predict(model, batch["image"], batch["category_id"])
            batch_scores = result["image_score"].cpu().numpy()
            labels.extend(batch["label"].tolist())
            scores.extend(batch_scores.tolist())
            batch_maps = result["anomaly_map"].cpu().numpy() if with_pixels or visualization_dir else None
            if with_pixels:
                if not batch["mask_valid"].all():
                    raise ValueError("Pixel evaluation requires anomaly masks")
                masks.append(batch["mask"].numpy())
                maps.append(batch_maps)
            for index, path in enumerate(batch["path"]):
                row = dict(image=path, category=category, label=int(batch["label"][index]), score=float(batch_scores[index]))
                if visualization_dir:
                    raw, overlay = save_prediction(visualization_dir, path, category, batch["image"][index], batch_maps[index])
                    row.update(probability_map=raw, overlay=overlay)
                predictions.append(row)
        metrics = image_metrics(labels, scores)
        if with_pixels:
            metrics.update(pixel_metrics(np.concatenate(masks), np.concatenate(maps)))
        per_category[category] = metrics
        all_labels.extend(labels)
        all_scores.extend(scores)
    overall = image_metrics(all_labels, all_scores)
    if with_pixels:
        for name in ("P-AUROC", "P-PRO"):
            overall[name] = float(np.mean([metrics[name] for metrics in per_category.values()]))
    return dict(overall=overall, per_category=per_category), predictions
