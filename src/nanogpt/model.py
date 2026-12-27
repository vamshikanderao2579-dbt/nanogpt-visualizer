"""
model.py — A GPT transformer from scratch in PyTorch.

This is the same architecture family as GPT-2/3/4 and Claude, at toy scale.
Every component the frontier labs scale up is here, readable:

    token embedding + position embedding
      -> N x [ LayerNorm -> causal self-attention -> residual
               LayerNorm -> MLP -> residual ]
      -> final LayerNorm -> linear head -> logits over vocabulary

Read top to bottom. The comments explain WHY each piece exists.
Nothing is imported from HuggingFace. If you understand this file,
you understand what a "pretraining run" is actually optimizing.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512     # must match your tokenizer
    block_size: int = 128     # context length: max tokens the model can see
    n_layer: int = 4          # transformer blocks (depth)
    n_head: int = 4           # attention heads per block
    n_embd: int = 128         # embedding width (the model's "thinking" size)
    dropout: float = 0.0      # 0 for tiny data; raise when overfitting


class CausalSelfAttention(nn.Module):
    """
    The heart of the transformer. Each token asks three questions:
      Query  "what am I looking for?"
      Key    "what do I contain?"
      Value  "what do I pass along if you attend to me?"
    Attention score = how well my Query matches your Key.
    Softmax turns scores into weights; output = weighted sum of Values.

    "Causal" = a token may only attend to itself and earlier tokens.
    Without that mask the model could cheat by reading the answer.
    Multiple heads = several of these lookups in parallel, each free to
    learn a different relation (syntax, coreference, position, ...).
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # One linear producing Q, K, V together (efficiency, not magic).
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # Causal mask: lower-triangular matrix of allowed positions.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, time (tokens), channels (embedding)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # Split embedding into heads: (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scores: (B, n_head, T, T). Scale by sqrt(head_dim) so softmax
        # doesn't saturate as dimensions grow — a small line, huge effect.
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)          # rows sum to 1: a distribution
        att = self.attn_drop(att)

        y = att @ v                            # weighted sum of values
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # merge heads
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """
    Per-token feed-forward network. Attention MOVES information between
    tokens; the MLP PROCESSES it within each token. Most of a large
    model's parameters (and arguably its stored "knowledge") live here.
    Expand 4x, GELU nonlinearity, project back.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """
    One transformer block. Two ideas make deep stacks trainable:
      Residual connections: x = x + sublayer(x). Gradients get a
        highway back to early layers; each block only learns a correction.
      Pre-LayerNorm: normalize BEFORE each sublayer (modern GPT style).
        Keeps activations stable as depth grows.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # communicate
        x = x + self.mlp(self.ln2(x))    # compute
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        # Token embedding: vocab_size vectors, one learned per token id.
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # Position embedding: attention alone is order-blind, so each
        # position gets its own learned vector added in.
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # Head: embedding -> score (logit) for every vocab token.
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying: head reuses the token embedding matrix transposed.
        # "Tokens that mean similar things should be predicted similarly."
        # Saves parameters and measurably helps. GPT-2 did this too.
        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        print(f"GPT: {self.num_params() / 1e6:.2f}M parameters "
              f"({cfg.n_layer} layers, {cfg.n_head} heads, "
              f"width {cfg.n_embd}, context {cfg.block_size})")

    def _init_weights(self, module: nn.Module) -> None:
        # Small random init: start near "uniform guessing", let training
        # carve structure. Scale 0.02 is the GPT-2 recipe.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor,
                targets: torch.Tensor | None = None):
        """
        idx:     (B, T) token ids in
        targets: (B, T) token ids the model should predict (idx shifted by 1)
        Returns logits (B, T, vocab) and, if targets given, the loss.

        THE PRETRAINING OBJECTIVE, in one line: cross-entropy between the
        model's predicted distribution for the next token and the actual
        next token, averaged over every position. Everything else in
        this repo exists to serve that one number going down.
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, "sequence longer than context"
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 0.8, top_k: int | None = 40) -> torch.Tensor:
        """
        Autoregressive sampling: predict next token, append it, repeat.
        This loop is literally how ChatGPT/Claude produce text.
          temperature < 1: sharper, safer. > 1: wilder.
          top_k: only sample among the k most likely tokens.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens (model's window).
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature   # last position only
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
