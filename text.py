import gzip
import html
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import ftfy
import regex
import torch
from torch import nn


def byte_alphabet():
    values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = values.copy()
    extra = 0
    for value in range(256):
        if value not in values:
            values.append(value)
            characters.append(256 + extra)
            extra += 1
    return dict(zip(values, map(chr, characters)))


class Tokenizer:
    def __init__(self, path=None):
        path = Path(path) if path else Path(__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            lines = stream.read().splitlines()[1:49152 - 256 - 2 + 1]
        merges = [tuple(line.split()) for line in lines]
        self.bytes = byte_alphabet()
        vocabulary = list(self.bytes.values())
        vocabulary += [character + "</w>" for character in vocabulary]
        vocabulary += ["".join(pair) for pair in merges]
        vocabulary += ["<|startoftext|>", "<|endoftext|>"]
        self.vocabulary = dict(zip(vocabulary, range(len(vocabulary))))
        self.ranks = dict(zip(merges, range(len(merges))))
        self.start = self.vocabulary["<|startoftext|>"]
        self.end = self.vocabulary["<|endoftext|>"]
        self.pattern = regex.compile(
            r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+",
            regex.IGNORECASE,
        )
        if len(self.vocabulary) != 49408 or self.end != 49407:
            raise ValueError("Expected the CLIP BPE vocabulary with 49408 entries")

    @lru_cache(maxsize=65536)
    def bpe(self, token):
        if token in ("<|startoftext|>", "<|endoftext|>"):
            return (token,)
        pieces = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(pieces) > 1:
            pairs = set(zip(pieces, pieces[1:]))
            pair = min(pairs, key=lambda item: self.ranks.get(item, float("inf")))
            if pair not in self.ranks:
                break
            merged = []
            index = 0
            while index < len(pieces):
                if index + 1 < len(pieces) and pieces[index:index + 2] == pair:
                    merged.append(pair[0] + pair[1])
                    index += 2
                else:
                    merged.append(pieces[index])
                    index += 1
            pieces = tuple(merged)
        return pieces

    def encode(self, text):
        text = " ".join(html.unescape(html.unescape(ftfy.fix_text(text))).split()).lower()
        output = []
        for token in self.pattern.findall(text):
            token = "".join(self.bytes[value] for value in token.encode("utf-8"))
            output.extend(self.vocabulary[piece] for piece in self.bpe(token))
        return output

    def tokenize(self, texts, context_length=77):
        if isinstance(texts, str):
            texts = [texts]
        output = torch.zeros(len(texts), context_length, dtype=torch.long)
        for index, text in enumerate(texts):
            tokens = [self.start] + self.encode(text) + [self.end]
            if len(tokens) > context_length:
                raise ValueError("A text prompt exceeds CLIP's context window")
            output[index, :len(tokens)] = torch.tensor(tokens)
        return output


class QuickGELU(nn.Module):
    def forward(self, tensor):
        return tensor * torch.sigmoid(1.702 * tensor)


class TextBlock(nn.Module):
    def __init__(self, width=768, heads=12):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_1 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(width, width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(width * 4, width)),
        ]))
        self.ln_2 = nn.LayerNorm(width)

    def forward(self, tokens, attn_mask):
        normalized = self.ln_1(tokens)
        attended = self.attn(normalized, normalized, normalized, attn_mask=attn_mask, need_weights=False)[0]
        tokens = tokens + attended
        return tokens + self.mlp(self.ln_2(tokens))


class TextTransformer(nn.Module):
    def __init__(self, width=768, layers=12, heads=12):
        super().__init__()
        self.resblocks = nn.ModuleList([TextBlock(width, heads) for _ in range(layers)])

    def forward(self, tokens, attn_mask):
        for block in self.resblocks:
            tokens = block(tokens, attn_mask)
        return tokens


class CLIPTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_length = 77
        self.token_embedding = nn.Embedding(49408, 768)
        self.positional_embedding = nn.Parameter(torch.empty(77, 768))
        self.transformer = TextTransformer()
        self.ln_final = nn.LayerNorm(768)
        self.text_projection = nn.Parameter(torch.empty(768, 768))
        self.register_buffer("attn_mask", torch.full((77, 77), float("-inf")).triu(1), persistent=False)

    def forward(self, token_ids):
        tokens = self.token_embedding(token_ids) + self.positional_embedding
        tokens = self.transformer(tokens.transpose(0, 1), self.attn_mask).transpose(0, 1)
        tokens = self.ln_final(tokens)
        rows = torch.arange(token_ids.shape[0], device=token_ids.device)
        return tokens[rows, token_ids.argmax(dim=-1)] @ self.text_projection
