from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 50_257
    context_length: int = 1_024
    n_layers: int = 12
    d_model: int = 768
    n_heads: int = 12
    d_ff: int = 3_072
    dropout: float = 0.0

    @property
    def d_head(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        return self.d_model // self.n_heads


GPT2_SMALL_CONFIG = GPTConfig()


class CausalSelfAttention(torch.nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        _ = config.d_head
        self.config = config
        self.qkv_projection = torch.nn.Linear(config.d_model, 3 * config.d_model)
        self.output_projection = torch.nn.Linear(config.d_model, config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        qkv = self.qkv_projection(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self._split_heads(q, batch_size, seq_len)
        k = self._split_heads(k, batch_size, seq_len)
        v = self._split_heads(v, batch_size, seq_len)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.output_projection(attended)

    def _split_heads(self, tensor: torch.Tensor, batch_size: int, seq_len: int) -> torch.Tensor:
        return tensor.view(
            batch_size,
            seq_len,
            self.config.n_heads,
            self.config.d_head,
        ).transpose(1, 2)


class FeedForward(torch.nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(config.d_model, config.d_ff),
            torch.nn.GELU(),
            torch.nn.Linear(config.d_ff, config.d_model),
            torch.nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GPTBlock(torch.nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = torch.nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.ffn_norm = torch.nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class GPTLanguageModel(torch.nn.Module):
    def __init__(self, config: GPTConfig = GPT2_SMALL_CONFIG) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = torch.nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = torch.nn.Embedding(config.context_length, config.d_model)
        self.dropout = torch.nn.Dropout(config.dropout)
        self.blocks = torch.nn.ModuleList(GPTBlock(config) for _ in range(config.n_layers))
        self.final_norm = torch.nn.LayerNorm(config.d_model)
        self.lm_head = torch.nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError("sequence length exceeds context length")

        positions = torch.arange(seq_len, device=input_ids.device).expand(batch_size, seq_len)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
        return logits, loss
