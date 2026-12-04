import torch
from torch import nn

from .text import Tokenizer


class PromptEncoder(nn.Module):
    def __init__(self, text_encoder, category_names, medical=False, context_length=8):
        super().__init__()
        if not 1 <= context_length < text_encoder.context_length - 2:
            raise ValueError("Invalid number of learnable context tokens")
        self.encoder = text_encoder.float().requires_grad_(False).eval()
        self.context_length = context_length
        states = (("normal", "healthy"), ("abnormal", "with a lesion")) if medical else (
            ("normal", "flawless"), ("abnormal", "damaged")
        )
        prefix = " ".join(["X"] * context_length)
        texts = [
            f"{prefix} {descriptor} {category.replace('_', ' ')}."
            for category in category_names
            for descriptors in states
            for descriptor in descriptors
        ]
        tokenizer = Tokenizer()
        token_ids = tokenizer.tokenize(texts, context_length=self.encoder.context_length)
        token_ids = token_ids.to(self.encoder.token_embedding.weight.device)
        with torch.no_grad():
            embeddings = self.encoder.token_embedding(token_ids)
        shape = (len(category_names), 4, self.encoder.context_length)
        self.register_buffer("token_ids", token_ids.reshape(shape), persistent=False)
        self.register_buffer("fixed_embeddings", embeddings.reshape(*shape, -1), persistent=False)
        self.context = nn.Parameter(embeddings.new_empty((context_length, embeddings.shape[-1])))
        nn.init.normal_(self.context, std=0.02)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, category_ids):
        unique_ids, inverse = category_ids.unique(sorted=True, return_inverse=True)
        token_ids = self.token_ids[unique_ids].flatten(0, 1)
        fixed = self.fixed_embeddings[unique_ids].flatten(0, 1)
        context = self.context.unsqueeze(0).expand(fixed.shape[0], -1, -1)
        prompts = torch.cat((fixed[:, :1], context, fixed[:, 1 + self.context_length:]), dim=1)
        tokens = (prompts + self.encoder.positional_embedding).transpose(0, 1)
        tokens = self.encoder.transformer(tokens, attn_mask=self.encoder.attn_mask)
        tokens = self.encoder.ln_final(tokens.transpose(0, 1))
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        features = tokens[rows, token_ids.argmax(dim=-1)] @ self.encoder.text_projection
        prototypes = features.reshape(unique_ids.numel(), 2, 2, -1).mean(dim=2)
        return prototypes[inverse]
