import numpy as np
import torch
from scipy.ndimage import label
from torch.nn import functional as F


def sample_region(height, width, attempts=256):
    for _ in range(attempts):
        field = F.interpolate(torch.rand(1, 1, 8, 8), size=(height, width), mode="bilinear", align_corners=False)
        threshold = torch.empty(()).uniform_(0.4, 0.9).item()
        components, count = label((field[0, 0] > threshold).numpy())
        if count == 0:
            continue
        areas = np.bincount(components.ravel())
        areas[0] = 0
        region = components == areas.argmax()
        if 0.01 <= region.mean() <= 0.20:
            return torch.from_numpy(region.copy()).unsqueeze(0)
    raise RuntimeError("Failed to sample a connected region with area between 1% and 20%")


def shuffle_patches(image, patch_size=8):
    channels, height, width = image.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Image dimensions must be divisible by the shuffle patch size")
    rows, columns = height // patch_size, width // patch_size
    patches = image.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    patches = patches.permute(1, 2, 0, 3, 4).reshape(-1, channels, patch_size, patch_size)
    patches = patches[torch.randperm(patches.shape[0], device=image.device)]
    return patches.reshape(rows, columns, channels, patch_size, patch_size).permute(2, 0, 3, 1, 4).reshape_as(image)


@torch.no_grad()
def synthesize_anomalies(clean_images):
    if clean_images.ndim != 4 or clean_images.shape[1:] != (3, 224, 224) or clean_images.shape[0] < 1:
        raise ValueError("Expected a nonempty RGB image batch at 224 x 224")
    if not clean_images.is_floating_point() or not torch.isfinite(clean_images).all():
        raise ValueError("Expected finite floating-point RGB images")
    if clean_images.min() < 0 or clean_images.max() > 1:
        raise ValueError("Synthesize anomalies before input normalization")
    corrupted, masks = [], []
    for image in clean_images:
        mask = sample_region(*image.shape[-2:]).to(device=image.device, dtype=image.dtype)
        if torch.rand(()).item() < 0.5:
            transformed = shuffle_patches(image)
        else:
            transformed = (image + torch.randn_like(image) * 0.15).clamp(0, 1)
        strength = torch.empty((), device=image.device).uniform_(0.3, 1.0)
        corrupted.append(image + mask * strength * (transformed - image))
        masks.append(mask)
    return torch.stack(corrupted), torch.stack(masks)
