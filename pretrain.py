import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .backbones import FrozenReconstruction, load_encoder
from .data import ImageDataset, read_manifest
from .runtime import resolve_device, seed_everything, write_csv, write_json


def reconstruction_loss(encoded, decoded):
    encoded = torch.stack(encoded)[:, :, 5:]
    decoded = torch.stack(decoded).flip(0)[:, :, 5:]
    losses = []
    for start in (0, 4):
        target = encoded[start:start + 4].mean(dim=0).flatten(1)
        prediction = decoded[start:start + 4].mean(dim=0).flatten(1)
        losses.append((1 - F.cosine_similarity(target, prediction, dim=1)).mean())
    return torch.stack(losses).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--dinov2-weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.workers < 0:
        raise ValueError("Invalid reconstruction pre-training options")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    samples = read_manifest(args.manifest, args.data_root, default_category="pretrain", default_label=0)
    if not samples or any(sample.label != 0 for sample in samples):
        raise ValueError("Reconstruction pre-training requires a nonempty, normal-only manifest")
    for sample in samples:
        if not Path(sample.image).is_file():
            raise FileNotFoundError(sample.image)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    model = FrozenReconstruction(load_encoder(args.dinov2_weights)).to(device).set_pretraining(True)
    for module in list(model.bottleneck.modules()) + list(model.decoder.modules()):
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.trunc_normal_(module.weight, std=0.01, a=-0.03, b=0.03)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, torch.nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    categories = sorted({sample.category for sample in samples})
    loader = DataLoader(ImageDataset(samples, categories), batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    iterator = iter(loader)
    history = []
    warmup = min(100, max(1, args.steps // 10))
    for step in range(args.steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        if step < warmup:
            multiplier = (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, args.steps - warmup - 1)
            multiplier = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * multiplier
        images = batch["image"].to(device)
        optimizer.zero_grad(set_to_none=True)
        encoded, decoded = model.reconstruction_features((images - mean) / std)
        loss = reconstruction_loss(encoded, decoded)
        if not torch.isfinite(loss):
            raise FloatingPointError("Reconstruction loss is not finite")
        loss.backward()
        optimizer.step()
        record = dict(step=step + 1, loss=loss.detach().item(), learning_rate=optimizer.param_groups[0]["lr"])
        history.append(record)
        if (step + 1) % 100 == 0 or step + 1 == args.steps:
            print(json.dumps(record), flush=True)
    state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if name.startswith(("bottleneck.", "decoder."))
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_state_dict=state), output)
    write_csv(output.with_suffix(".history.csv"), history)
    write_json(output.with_suffix(".json"), dict(
        manifest=str(Path(args.manifest).resolve()),
        dinov2_weights=str(Path(args.dinov2_weights).resolve()),
        steps=args.steps,
        seed=args.seed,
        normal_images=len(samples),
        objective="two_group_global_cosine",
    ))
    print(str(output.resolve()))


if __name__ == "__main__":
    main()
