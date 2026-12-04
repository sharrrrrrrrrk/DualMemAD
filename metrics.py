import numpy as np
from scipy.ndimage import label
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve


def image_metrics(labels, scores):
    labels = np.asarray(labels, dtype=np.uint8)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected equally sized finite label and score vectors")
    if np.unique(labels).size < 2:
        return {"I-AUROC": None, "I-AUPR": None}
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "I-AUROC": float(roc_auc_score(labels, scores) * 100),
        "I-AUPR": float(auc(recall, precision) * 100),
    }


def region_overlap_auc(masks, maps, max_fpr=0.30):
    if not 0 < max_fpr <= 1:
        raise ValueError("Maximum FPR must lie in (0, 1]")
    masks = np.asarray(masks, dtype=bool)
    maps = np.asarray(maps, dtype=np.float32)
    if masks.shape != maps.shape or masks.ndim != 3 or not np.isfinite(maps).all():
        raise ValueError("Expected matching finite [N, H, W] masks and anomaly maps")
    weights = np.ones(masks.shape, dtype=np.float32)
    regions = 0
    for index, mask in enumerate(masks):
        components, count = label(mask)
        sizes = np.bincount(components.ravel())
        regions += count
        if count:
            inverse_area = np.zeros(sizes.shape, dtype=np.float32)
            inverse_area[1:] = 1.0 / sizes[1:]
            weights[index][mask] = inverse_area[components[mask]]
    if regions == 0 or masks.all():
        raise ValueError("PRO requires foreground regions and background pixels")
    fpr, overlap, _ = roc_curve(
        masks.ravel(), maps.ravel(), sample_weight=weights.ravel(), drop_intermediate=False
    )
    below = fpr < max_fpr
    x = np.concatenate((fpr[below], [max_fpr]))
    y = np.concatenate((overlap[below], [np.interp(max_fpr, fpr, overlap)]))
    return float(auc(x, y) / max_fpr * 100)


def pixel_metrics(masks, maps):
    masks = np.asarray(masks, dtype=bool)
    maps = np.asarray(maps, dtype=np.float32)
    if masks.shape != maps.shape or masks.ndim != 3 or not np.isfinite(maps).all():
        raise ValueError("Expected matching finite [N, H, W] masks and maps")
    if masks.all() or not masks.any():
        raise ValueError("Pixel metrics require both foreground and background pixels")
    return {
        "P-AUROC": float(roc_auc_score(masks.ravel(), maps.ravel()) * 100),
        "P-PRO": region_overlap_auc(masks, maps),
    }
