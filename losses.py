import torch


def adaptation_loss(probabilities, masks, epsilon=1e-6):
    probabilities = probabilities.float()
    masks = masks.float()
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if probabilities.ndim != 4 or probabilities.shape[1] != 2:
        raise ValueError("Expected probabilities of shape [B, 2, H, W]")
    if masks.shape != probabilities[:, 1].shape:
        raise ValueError("Mask and probability grids must match")
    if not torch.all((masks == 0) | (masks == 1)):
        raise ValueError("Synthetic supervision masks must be binary")
    normal, abnormal = probabilities.unbind(dim=1)
    true_probability = masks * abnormal + (1 - masks) * normal
    class_weight = 0.75 * masks + 0.25 * (1 - masks)
    focal = -(class_weight * (1 - true_probability).pow(2) * true_probability.clamp_min(epsilon).log()).mean()
    intersection = (abnormal * masks).flatten(1).sum(dim=1)
    denominator = abnormal.flatten(1).sum(dim=1) + masks.flatten(1).sum(dim=1)
    dice = (1 - (2 * intersection + epsilon) / (denominator + epsilon)).mean()
    return {"loss": focal + dice, "focal": focal, "dice": dice}
