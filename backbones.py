from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import DINOv2Encoder
from .text import CLIPTextEncoder


class FeedForward(nn.Module):
    def __init__(self, dim, dropout=0.0, noisy=False):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.noisy = noisy

    def forward(self, tokens):
        if self.noisy:
            tokens = self.drop(tokens)
        return self.drop(self.fc2(self.drop(self.act(self.fc1(tokens)))))


class LinearAttention(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, tokens):
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, self.heads, dim // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query, key = F.elu(query) + 1, F.elu(key) + 1
        context = key.transpose(-2, -1) @ value
        denominator = (query * key.sum(dim=-2, keepdim=True)).sum(dim=-1, keepdim=True)
        output = (query @ context) / denominator.clamp_min(1e-6)
        return self.proj(output.transpose(1, 2).reshape(batch, length, dim))


class DecoderBlock(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-8)
        self.attn = LinearAttention(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-8)
        self.mlp = FeedForward(dim)

    def forward(self, tokens):
        tokens = tokens + self.attn(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


class FrozenReconstruction(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        if encoder.embed_dim != 768 or encoder.num_register_tokens != 4:
            raise ValueError("Expected DINOv2 ViT-B/14 with four register tokens")
        if encoder.patch_size != 14 or getattr(encoder, "chunked_blocks", False):
            raise ValueError("Expected patch_size=14 and block_chunks=0")
        self.encoder = encoder
        self.bottleneck = nn.ModuleList([FeedForward(768, dropout=0.2, noisy=True)])
        self.decoder = nn.ModuleList([DecoderBlock() for _ in range(8)])
        self.target_layers = tuple(range(2, 10))
        self.pretraining = False
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(mode if self.pretraining else False)
        self.encoder.eval()
        return self

    def set_pretraining(self, enabled=True):
        self.pretraining = enabled
        self.encoder.requires_grad_(False)
        self.bottleneck.requires_grad_(enabled)
        self.decoder.requires_grad_(enabled)
        return self.train(enabled)

    @torch.no_grad()
    def encoder_features(self, images):
        tokens = self.encoder.prepare_tokens_with_masks(images)
        features = []
        for index, block in enumerate(self.encoder.blocks):
            if index > self.target_layers[-1]:
                break
            tokens = block(tokens)
            if index in self.target_layers:
                features.append(tokens)
        if len(features) != 8:
            raise ValueError("The reconstruction encoder must expose eight target layers")
        return features

    def reconstruction_features(self, images):
        features = self.encoder_features(images)
        tokens = torch.stack(features).mean(dim=0)
        for block in self.bottleneck:
            tokens = block(tokens)
        outputs = []
        for block in self.decoder:
            tokens = block(tokens)
            outputs.append(tokens)
        return features, outputs

    def forward(self, images):
        _, decoded = self.reconstruction_features(images)
        outputs = []
        for tokens in decoded:
            spatial = tokens[:, 1 + self.encoder.num_register_tokens:]
            if spatial.shape[1:] != (256, 768):
                raise ValueError("Expected a 16 x 16 decoder grid with 768 channels")
            outputs.append(spatial.transpose(1, 2).reshape(images.shape[0], 768, 16, 16))
        return outputs


def read_weights(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    if not isinstance(state, dict):
        raise ValueError("Expected a tensor state dictionary")
    return {key.removeprefix("module."): value for key, value in state.items()}


def load_encoder(encoder_weights):
    encoder_state = read_weights(encoder_weights)
    encoder = DINOv2Encoder()
    encoder.load_state_dict(encoder_state, strict=True)
    return encoder.float().requires_grad_(False).eval()


def load_reconstruction(encoder_weights, reconstruction_weights):
    reconstruction_state = read_weights(reconstruction_weights)
    model = FrozenReconstruction(load_encoder(encoder_weights))
    for name in ("bottleneck", "decoder"):
        prefix = name + "."
        state = {
            key[len(prefix):]: value
            for key, value in reconstruction_state.items()
            if key.startswith(prefix)
        }
        getattr(model, name).load_state_dict(state, strict=True)
    return model.float().eval()


def load_clip_text(path, torchscript=False):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    if torchscript:
        state = torch.jit.load(str(path), map_location="cpu").state_dict()
    else:
        state = read_weights(path)
    text = CLIPTextEncoder()
    expected = text.state_dict()
    text_state = {}
    for key in expected:
        if key in state:
            text_state[key] = state[key]
        elif "text." + key in state:
            text_state[key] = state["text." + key]
    text.load_state_dict(text_state, strict=True)
    return text.float().requires_grad_(False).eval()


def build_model(
    category_names,
    dinov2_weights,
    reconstruction_weights,
    clip_weights,
    medical=False,
    clip_torchscript=False,
    **options,
):
    from .model import DualMemAD

    reconstruction = load_reconstruction(dinov2_weights, reconstruction_weights)
    text = load_clip_text(clip_weights, torchscript=clip_torchscript)
    return DualMemAD(reconstruction, text, category_names, medical=medical, **options)
