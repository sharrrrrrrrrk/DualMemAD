import torch
from torch import nn


class DualMemory(nn.Module):
    def __init__(self, categories, dim=768, momentum=0.9):
        super().__init__()
        if categories < 1 or not 0 <= momentum < 1:
            raise ValueError("Invalid memory size or EMA momentum")
        self.momentum = momentum
        self.register_buffer("vision", torch.zeros(categories, dim))
        self.register_buffer("prompt", torch.zeros(categories, dim))
        self.register_buffer("initialized", torch.zeros(categories, dtype=torch.bool))

    def category_means(self, category_ids, vision, prompt):
        counts = torch.bincount(category_ids, minlength=self.vision.shape[0])
        vision_sum = torch.zeros_like(self.vision).index_add_(0, category_ids, vision)
        prompt_sum = torch.zeros_like(self.prompt).index_add_(0, category_ids, prompt)
        denominator = counts.clamp_min(1).unsqueeze(1)
        return counts > 0, vision_sum / denominator, prompt_sum / denominator

    @torch.no_grad()
    def initialize(self, category_ids, vision, prompt):
        present, vision_mean, prompt_mean = self.category_means(category_ids, vision, prompt)
        if not present.all():
            raise ValueError("Initialization requires normal references for every category")
        self.vision.copy_(vision_mean)
        self.prompt.copy_(prompt_mean)
        self.initialized.fill_(True)

    @torch.no_grad()
    def update(self, category_ids, vision, prompt):
        present, vision_mean, prompt_mean = self.category_means(category_ids, vision, prompt)
        if not self.initialized[present].all():
            raise RuntimeError("Initialize memories before EMA updates")
        momentum = self.momentum
        self.vision[present] = momentum * self.vision[present] + (1 - momentum) * vision_mean[present]
        self.prompt[present] = momentum * self.prompt[present] + (1 - momentum) * prompt_mean[present]

    def forward(self, category_ids):
        if not self.initialized[category_ids].all():
            raise RuntimeError("Initialize or restore category memories before prediction")
        return self.vision[category_ids], self.prompt[category_ids]
