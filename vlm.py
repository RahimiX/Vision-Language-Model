from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels: int = 3, embed_dim: int = 384, patch_size: int = 16, image_size: int = 224):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + self.num_patches, embed_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, E, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, N, E)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim: int, num_layers: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_layers: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, 1024, embed_dim) * 0.02)  # max length
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(
        self,
        tgt_tokens: torch.Tensor,
        memory: Optional[torch.Tensor],
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # tgt_tokens: (B, T)
        x = self.token_embed(tgt_tokens)
        pos = self.pos_embed[:, : x.size(1), :]
        x = x + pos
        # Causal mask for autoregressive decoding
        T = x.size(1)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        x = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=causal_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        logits = self.lm_head(x)
        return logits


class SimpleVLM(nn.Module):
    """
    A compact Vision-Language encoder-decoder:
      - Image encoder: patch embedding + Transformer encoder -> CLS pooled embedding
      - Text decoder: Transformer decoder generates tokens conditioned on image or optional text-encoder memory

    Supports two modes:
      1) Image-to-text: provide pixel_values and decoder_input_ids
      2) Text-to-text: omit pixel_values; model behaves like a text-only seq2seq (memory=None)
    """

    def __init__(
        self,
        vocab_size: int,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 384,
        enc_layers: int = 6,
        dec_layers: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        self.vision_embed = PatchEmbedding(
            in_channels=3,
            embed_dim=embed_dim,
            patch_size=patch_size,
            image_size=image_size,
        )
        self.vision_encoder = TransformerEncoder(embed_dim, enc_layers, num_heads, mlp_ratio, dropout)
        self.vision_ln = nn.LayerNorm(embed_dim)

        self.decoder = TransformerDecoder(vocab_size, embed_dim, dec_layers, num_heads, mlp_ratio, dropout)

    def encode_image(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # pixel_values: (B, C, H, W)
        x = self.vision_embed(pixel_values)
        x = self.vision_encoder(x)
        x = self.vision_ln(x)
        # memory for cross-attention: keep full sequence including CLS
        memory = x
        # No padding mask for images; return zeros
        pad_mask = torch.zeros(memory.size(0), memory.size(1), dtype=torch.bool, device=memory.device)
        return memory, pad_mask

    def forward(
        self,
        decoder_input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        memory: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pixel_values is not None:
            memory, memory_key_padding_mask = self.encode_image(pixel_values)
        logits = self.decoder(
            tgt_tokens=decoder_input_ids,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        return logits


