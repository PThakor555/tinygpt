"""
Step 2: the model. A decoder-only transformer (GPT), written from scratch.

Reading order, top to bottom:
    GPTConfig            hyperparameters
    CausalSelfAttention  the core idea: each token looks at the tokens before it
    MLP                  a per-token feed-forward network
    Block                attention + MLP, each wrapped in LayerNorm + residual
    GPT                  embeddings -> N blocks -> logits, plus generate()

Shape notation used in comments:
    B = batch size, T = sequence length (time), C = embedding dim (n_embd)
    H = number of heads, D = head dim (C // H), V = vocab size
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256   # max context length the model can see
    n_layer: int = 6        # number of transformer blocks
    n_head: int = 6         # attention heads per block
    n_embd: int = 384       # embedding / residual stream width
    dropout: float = 0.2


class CausalSelfAttention(nn.Module):
    """
    Multi-head masked self-attention, written out by hand.

    For every position, we compute a query ("what am I looking for?"),
    a key ("what do I contain?") and a value ("what do I hand over if picked?").
    Attention weights = softmax(Q @ K^T / sqrt(D)), with future positions
    masked out so token t can only attend to tokens 0..t.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # one linear layer produces Q, K and V for all heads at once
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        # mixes the heads' outputs back together
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # lower-triangular causal mask; a buffer moves with .to(device)
        # but is not a trainable parameter
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):
        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=2)                 # each (B, T, C)
        # split the channel dim into heads: (B, T, C) -> (B, H, T, D)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # attention scores: how much each query matches each key
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, H, T, T)
        # causal mask: no peeking at the future
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        y = att @ v                                            # (B, H, T, D)
        # put the heads back side by side: (B, H, T, D) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))

        # Once you've understood the above, all of it (scores, mask, softmax,
        # dropout, @ v) can be replaced by one fused, much faster call:
        #   y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
        #                                      dropout_p=self.attn_drop.p if self.training else 0)


class MLP(nn.Module):
    """Position-wise feed-forward net: expand 4x, nonlinearity, project back."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """
    One transformer block, "pre-norm" style (as in GPT-2):
        x = x + attn(ln(x))     tokens communicate
        x = x + mlp(ln(x))      each token thinks on its own
    The residual (+) connections keep gradients flowing through deep stacks.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        # token embedding: id -> vector
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # positional embedding: *learned*, one vector per position 0..block_size-1.
        # Attention by itself is order-blind; this is what tells the model where
        # each token sits. (Exercise: swap in fixed sinusoidal encodings.)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # final projection from the residual stream back to vocab logits
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # weight tying: input embedding and output projection share weights.
        # Fewer parameters and usually slightly better results.
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        print(f"model parameters: {self.num_params() / 1e6:.2f}M")

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        # the position table isn't "real" capacity, so it's left out, as in GPT-2
        return sum(p.numel() for p in self.parameters()) - self.pos_emb.weight.numel()

    def forward(self, idx, targets=None):
        """
        idx:     (B, T) token ids
        targets: (B, T) the same sequence shifted left by one, i.e. the
                 "next token" at every position. If given, returns the loss.
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"

        pos = torch.arange(T, device=idx.device)                # (T,)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))     # (B, T, C)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                 # (B, T, V)

        loss = None
        if targets is not None:
            # cross-entropy over every position at once: flatten B and T
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Autoregressive sampling: predict the next token, append it, repeat.
        temperature < 1 makes output safer/more repetitive, > 1 more random.
        top_k keeps only the k most likely tokens before sampling.
        """
        for _ in range(max_new_tokens):
            # crop context to the last block_size tokens
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature              # only the last position
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)    # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
