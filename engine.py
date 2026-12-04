import math
from pathlib import Path

import torch

from .losses import adaptation_loss
from .synthetic import synthesize_anomalies


@torch.no_grad()
def initialize_memory(model, support_images, support_ids, batch_size=8):
    if batch_size < 1:
        raise ValueError("Memory initialization batch size must be positive")
    support_images = support_images.detach().to(device=model.device, dtype=torch.float32)
    support_ids = support_ids.to(device=model.device)
    model.validate_inputs(support_images, support_ids)
    vision, prompt = [], []
    for start in range(0, support_images.shape[0], batch_size):
        stop = start + batch_size
        visual_summary, prompt_summary = model.memory_summaries(support_images[start:stop], support_ids[start:stop])
        vision.append(visual_summary)
        prompt.append(prompt_summary)
    model.memory.initialize(support_ids, torch.cat(vision), torch.cat(prompt))


def adapt(model, support_images, support_ids, epochs=15, learning_rate=1e-3, weight_decay=0.01, seed=0, on_epoch=None):
    if epochs < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Invalid adaptation hyperparameters")
    torch.manual_seed(seed)
    model.float()
    support_images = support_images.detach().to(device=model.device, dtype=torch.float32)
    support_ids = support_ids.to(device=model.device)
    model.validate_inputs(support_images, support_ids)
    counts = torch.bincount(support_ids, minlength=len(model.category_names))
    if (counts == 0).any() or not (counts == counts[0]).all():
        raise ValueError("Provide the same positive number of normal references for every category")
    initialize_memory(model, support_images, support_ids)
    model.train()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    steps = math.ceil(support_images.shape[0] / 8)
    history = []
    for epoch in range(epochs):
        totals = dict(loss=0.0, focal=0.0, dice=0.0)
        for _ in range(steps):
            indices = torch.randint(support_images.shape[0], (8,), device=model.device)
            clean, category_ids = support_images[indices], support_ids[indices]
            corrupted, masks = synthesize_anomalies(clean)
            images = torch.cat((clean, corrupted))
            batch_ids = torch.cat((category_ids, category_ids))
            targets = torch.cat((torch.zeros_like(masks), masks))
            optimizer.zero_grad(set_to_none=True)
            losses = adaptation_loss(model(images, batch_ids)["probabilities"], targets)
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("Adaptation loss is not finite")
            losses["loss"].backward()
            optimizer.step()
            with torch.no_grad():
                vision, prompt = model.memory_summaries(clean, category_ids)
                model.memory.update(category_ids, vision, prompt)
            for name in totals:
                totals[name] += losses[name].detach().item()
        history.append(dict(epoch=epoch + 1, **{name: value / steps for name, value in totals.items()}))
        if on_epoch is not None:
            on_epoch(history[-1])
    model.eval()
    return history


@torch.no_grad()
def predict(model, images, category_ids):
    model.eval()
    images = images.to(device=model.device, dtype=torch.float32)
    category_ids = category_ids.to(device=model.device)
    return model(images, category_ids)


def adaptation_state(model):
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name in names or name.startswith("memory.")
    }


def save_adaptation(model, path, metadata=None):
    if not model.memory.initialized.all():
        raise RuntimeError("Initialize memories before saving an adaptation checkpoint")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "dualmemad-core-v1",
        "categories": list(model.category_names),
        "config": model.config,
        "metadata": metadata or {},
        "state": {name: tensor.detach().cpu() for name, tensor in adaptation_state(model).items()},
    }, path)


def load_adaptation(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "dualmemad-core-v1":
        raise ValueError("Expected a DualMemAD core adaptation checkpoint")
    if checkpoint["categories"] != list(model.category_names) or checkpoint["config"] != model.config:
        raise ValueError("Checkpoint categories, category order, and configuration must match the model")
    state = checkpoint["state"]
    expected = adaptation_state(model)
    if set(state) != set(expected):
        raise ValueError("Checkpoint must contain every trainable parameter and both memory banks")
    if any(state[name].shape != expected[name].shape for name in expected):
        raise ValueError("Checkpoint tensor shapes do not match the model")
    if not state["memory.initialized"].all():
        raise ValueError("Checkpoint has uninitialized category memories")
    model.load_state_dict(state, strict=False)
    model.eval()
    return model
