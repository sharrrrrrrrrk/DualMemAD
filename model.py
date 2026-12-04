import torch
from torch import nn
from torch.nn import functional as F

from .memory import DualMemory
from .prompts import PromptEncoder


class DualMemAD(nn.Module):
    def __init__(
        self,
        reconstruction,
        text_encoder,
        category_names,
        medical=False,
        context_length=8,
        num_queries=8,
        momentum=0.9,
        temperature=0.07,
    ):
        super().__init__()
        if isinstance(category_names, str):
            raise ValueError("Provide a sequence of category names, not a single string")
        category_names = tuple(category_names)
        if any(not isinstance(name, str) or not name.strip() for name in category_names):
            raise ValueError("Each category needs a nonempty text name")
        if not category_names or len(set(category_names)) != len(category_names):
            raise ValueError("Category names must be nonempty and unique")
        if num_queries < 1 or temperature <= 0:
            raise ValueError("Query count and temperature must be positive")
        self.category_names = category_names
        self.config = dict(
            medical=medical,
            context_length=context_length,
            num_queries=num_queries,
            momentum=momentum,
            temperature=temperature,
        )
        self.reconstruction = reconstruction.float().requires_grad_(False).eval()
        self.prompts = PromptEncoder(text_encoder, category_names, medical, context_length)
        self.adapters = nn.ModuleList([nn.Conv2d(768, 768, 1) for _ in range(4)])
        self.latent_queries = nn.Parameter(torch.empty(num_queries, 768))
        nn.init.normal_(self.latent_queries, std=0.02)
        self.cross_attention = nn.MultiheadAttention(768, 8, dropout=0.0, batch_first=True)
        self.memory = DualMemory(len(category_names), momentum=momentum)
        self.fusion_weights = nn.Parameter(torch.full((4,), 0.25))
        self.query_scales = nn.Parameter(torch.ones(2))
        self.temperature = temperature
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @property
    def device(self):
        return self.latent_queries.device

    def train(self, mode=True):
        super().train(mode)
        self.reconstruction.eval()
        self.prompts.encoder.eval()
        return self

    def validate_inputs(self, images, category_ids):
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224) or images.shape[0] < 1:
            raise ValueError("Images must have shape [B, 3, 224, 224], with B > 0")
        if images.dtype != torch.float32 or images.device != self.device:
            raise ValueError("Images must be float32 tensors on the model device")
        if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError("Expected finite RGB intensities in [0, 1], before normalization")
        if category_ids.dtype != torch.long or category_ids.shape != (images.shape[0],):
            raise ValueError("Category IDs must be a long tensor of shape [B]")
        if category_ids.device != images.device:
            raise ValueError("Category IDs and images must share a device")
        if category_ids.min() < 0 or category_ids.max() >= len(self.category_names):
            raise ValueError("Category ID is outside the configured category list")

    def encode_visual(self, images):
        outputs = self.reconstruction((images - self.image_mean) / self.image_std)
        if len(outputs) != 8:
            raise ValueError("Expected eight unfused decoder outputs")
        features = [
            F.normalize(adapter((outputs[2 * index] + outputs[2 * index + 1]) / 2), dim=1)
            for index, adapter in enumerate(self.adapters)
        ]
        tokens = torch.cat([feature.flatten(2).transpose(1, 2) for feature in features], dim=1)
        queries = self.latent_queries.unsqueeze(0).expand(images.shape[0], -1, -1)
        context, _ = self.cross_attention(queries, tokens, tokens, need_weights=False)
        return features, context.mean(dim=1), features[0].mean(dim=(2, 3))

    def memory_summaries(self, images, category_ids):
        self.validate_inputs(images, category_ids)
        _, object_context, global_context = self.encode_visual(images)
        text_context = self.prompts(category_ids).mean(dim=1)
        return (object_context + global_context) / 2, (text_context + object_context) / 2

    def forward(self, images, category_ids):
        self.validate_inputs(images, category_ids)
        vision_memory, prompt_memory = self.memory(category_ids)
        features, object_context, global_context = self.encode_visual(images)
        prototypes = self.prompts(category_ids)
        contexts = torch.stack((object_context, global_context, vision_memory, prompt_memory), dim=1)
        guidance = (contexts * self.fusion_weights.view(1, 4, 1)).sum(dim=1)
        queries = F.normalize(
            prototypes + self.query_scales.view(1, 2, 1) * guidance.unsqueeze(1), dim=-1
        )
        similarities = torch.stack([
            torch.einsum("bchw,brc->brhw", feature, queries) for feature in features
        ]).mean(dim=0)
        probabilities = (similarities.float() / self.temperature).softmax(dim=1)
        probabilities = F.interpolate(probabilities, size=(224, 224), mode="bilinear", align_corners=False)
        anomaly_map = probabilities[:, 1]
        return {
            "probabilities": probabilities,
            "anomaly_map": anomaly_map,
            "image_score": anomaly_map.flatten(1).amax(dim=1),
        }
