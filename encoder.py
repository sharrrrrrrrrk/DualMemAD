import torch
from torch import nn
from torch.nn import functional as F


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, 768, kernel_size=14, stride=14)

    def forward(self, images):
        return self.proj(images).flatten(2).transpose(1, 2)


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(768))

    def forward(self, tokens):
        return tokens * self.gamma


class EncoderAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.proj = nn.Linear(768, 768)

    def forward(self, tokens):
        batch, length, dim = tokens.shape
        qkv = self.qkv(tokens).reshape(batch, length, 3, 12, 64).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        attention = ((query * (64 ** -0.5)) @ key.transpose(-2, -1)).softmax(dim=-1)
        output = (attention @ value).transpose(1, 2).reshape(batch, length, dim)
        return self.proj(output)


class EncoderMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)

    def forward(self, tokens):
        return self.fc2(F.gelu(self.fc1(tokens)))


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = EncoderAttention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = EncoderMLP()
        self.ls2 = LayerScale()

    def forward(self, tokens):
        tokens = tokens + self.ls1(self.attn(self.norm1(tokens)))
        return tokens + self.ls2(self.mlp(self.norm2(tokens)))


class DINOv2Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = 768
        self.patch_size = 14
        self.num_register_tokens = 4
        self.patch_embed = PatchEmbedding()
        self.cls_token = nn.Parameter(torch.empty(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.empty(1, 1370, 768))
        self.register_tokens = nn.Parameter(torch.empty(1, 4, 768))
        self.mask_token = nn.Parameter(torch.empty(1, 768))
        self.blocks = nn.ModuleList([EncoderBlock() for _ in range(12)])
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.interpolate_antialias = False
        self.interpolate_offset = 0.1
        self.chunked_blocks = False

    def positional_encoding(self, height, width):
        grid_height, grid_width = height // 14, width // 14
        if (grid_height, grid_width) == (37, 37):
            return self.pos_embed
        patches = self.pos_embed[:, 1:].reshape(1, 37, 37, 768).permute(0, 3, 1, 2)
        patches = F.interpolate(
            patches,
            scale_factor=((grid_height + self.interpolate_offset) / 37, (grid_width + self.interpolate_offset) / 37),
            mode="bicubic",
            antialias=self.interpolate_antialias,
            recompute_scale_factor=False,
        )
        if patches.shape[-2:] != (grid_height, grid_width):
            raise ValueError("Position interpolation produced an incorrect spatial grid")
        patches = patches.permute(0, 2, 3, 1).reshape(1, grid_height * grid_width, 768)
        return torch.cat((self.pos_embed[:, :1], patches), dim=1)

    def prepare_tokens_with_masks(self, images, masks=None):
        batch, channels, height, width = images.shape
        if channels != 3 or height % 14 or width % 14:
            raise ValueError("DINOv2 requires RGB dimensions divisible by 14")
        tokens = self.patch_embed(images)
        if masks is not None:
            tokens = torch.where(masks.unsqueeze(-1), self.mask_token.unsqueeze(0), tokens)
        tokens = torch.cat((self.cls_token.expand(batch, -1, -1), tokens), dim=1)
        tokens = tokens + self.positional_encoding(height, width)
        return torch.cat((tokens[:, :1], self.register_tokens.expand(batch, -1, -1), tokens[:, 1:]), dim=1)

    def forward(self, images):
        tokens = self.prepare_tokens_with_masks(images)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)[:, 5:]
