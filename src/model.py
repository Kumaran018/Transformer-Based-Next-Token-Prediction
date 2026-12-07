"""Decoder-only GPT-style Transformer implemented from scratch in PyTorch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Masked multi-head self-attention enforcing autoregressive left-to-right flow."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer(
            "causal_mask",
            mask.view(1, 1, config.block_size, config.block_size),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, emb_dim = x.size()

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(
            self.causal_mask[:, :, :seq_len, :seq_len] == 0, float("-inf")
        )
        weights = F.softmax(scores, dim=-1)
        dropped_weights = self.attn_dropout(weights)

        out = dropped_weights @ v
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, emb_dim)
        out = self.resid_dropout(self.c_proj(out))

        return out, (weights if return_attention else None)


class FeedForward(nn.Module):
    """Position-wise two-layer feed-forward network with GELU activation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm decoder block combining causal self-attention and MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, attn_weights = self.attn(
            self.ln_1(x), return_attention=return_attention
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, attn_weights


class GPTLanguageModel(nn.Module):
    """Decoder-only Transformer trained with next-token cross-entropy loss."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        residual_scale = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight") or name.endswith("mlp.net.2.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        """Return total number of unique trainable parameters."""
        return sum(p.numel() for p in self.parameters())

    def _encode_hidden(
        self, idx: torch.Tensor, return_attentions: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        _, seq_len = idx.size()
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds block_size ({self.config.block_size})."
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(positions)
        x = self.drop(tok_emb + pos_emb)

        attentions: list[torch.Tensor] = []
        for block in self.blocks:
            x, attn_weights = block(x, return_attention=return_attentions)
            if attn_weights is not None:
                attentions.append(attn_weights)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, attentions

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute vocabulary logits and optional next-token cross-entropy loss."""
        logits, _ = self._encode_hidden(idx, return_attentions=False)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def inspect_attentions(
        self, idx: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run a forward pass returning logits and per-layer attention maps."""
        logits, attentions = self._encode_hidden(idx, return_attentions=True)
        return logits, attentions

    @staticmethod
    def _filter_logits(
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Apply temperature scaling, top-k truncation, and nucleus (top-p) filtering."""
        if temperature <= 0:
            raise ValueError("temperature must be > 0 (use greedy=True for argmax).")

        scaled = logits / temperature

        if top_k is not None and top_k > 0:
            k = min(top_k, scaled.size(-1))
            threshold = torch.topk(scaled, k, dim=-1).values[..., -1, None]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                scaled, descending=True, dim=-1
            )
            cumulative_probs = torch.cumsum(
                F.softmax(sorted_logits, dim=-1), dim=-1
            )
            sorted_remove = cumulative_probs > top_p
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = False
            remove_mask = sorted_remove.scatter(
                dim=-1, index=sorted_indices, src=sorted_remove
            )
            scaled = scaled.masked_fill(remove_mask, float("-inf"))

        return scaled

    @torch.no_grad()
    def predict_next_token(
        self,
        idx: torch.Tensor,
        top_k: int = 10,
        temperature: float = 1.0,
    ) -> tuple[list[int], list[float]]:
        """Return the top-k predicted next token IDs and probabilities for a single prompt."""
        was_training = self.training
        self.eval()
        try:
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            next_logits = logits[0, -1, :] / max(temperature, 1e-6)
            probs = F.softmax(next_logits, dim=-1)
            k = min(top_k, probs.size(-1))
            top_probs, top_ids = torch.topk(probs, k)
            return top_ids.tolist(), top_probs.tolist()
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        greedy: bool = False,
    ) -> torch.Tensor:
        """Autoregressively generate max_new_tokens given an initial context idx."""
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.config.block_size :]
                logits, _ = self(idx_cond)
                next_logits = logits[:, -1, :]
                if greedy:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    filtered = self._filter_logits(
                        next_logits,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                    probs = F.softmax(filtered, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, next_token), dim=1)
            return idx
        finally:
            if was_training:
                self.train()
