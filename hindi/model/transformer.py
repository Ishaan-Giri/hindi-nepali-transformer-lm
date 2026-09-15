"""
Decoder-only (GPT-style) Transformer language model, implemented from scratch
in PyTorch using only primitive layers (nn.Linear, nn.Embedding, nn.LayerNorm,
nn.Dropout). No nn.Transformer*, no HuggingFace model classes, no pre-built
attention block.

Architecture (see report/phase2 for full justification):
  - Token embeddings + learned absolute positional embeddings, summed.
  - N pre-norm Transformer blocks: causal multi-head self-attention sublayer,
    GELU feed-forward sublayer, residual connections around both.
  - Final LayerNorm, then a linear head to vocab logits (tied with the input
    token embedding matrix).

Positional scheme: learned absolute embeddings, one row per position up to
`max_seq_len`. This hard-caps the maximum sequence length the model can ever
be run on at `max_seq_len` (there is no embedding row beyond that index) --
unlike RoPE/sinusoidal schemes, this model cannot be run on longer sequences
at inference time without retraining or interpolating the position table.

Pre-norm (LayerNorm applied to the sublayer's input, before attention/FFN,
inside the residual branch) rather than post-norm: with N=8 stacked blocks,
pre-norm keeps the residual stream's gradient path free of repeated
normalization, which is what makes deep stacks trainable without careful
learning-rate warmup tuning that post-norm typically needs.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention, implemented from first principles.

    Given X of shape (B, T, d_model), computes Q = X W_Q, K = X W_K, V = X W_V,
    reshapes each into (B, n_heads, T, head_dim), applies scaled dot-product
    attention with an additive causal mask (0 on allowed positions, -inf on
    future positions) so position t can only attend to positions <= t, then
    concatenates heads back to (B, T, d_model) and applies the output
    projection W_O.
    """

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, attn_dropout: float, resid_dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Single fused projection for Q, K, V (equivalent to three separate
        # nn.Linear layers, just one matmul instead of three).
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.attn_dropout = nn.Dropout(attn_dropout)
        self.resid_dropout = nn.Dropout(resid_dropout)

        # Upper-triangular causal mask, precomputed once and reused. Registered
        # as a buffer (not a parameter) so it moves with .to(device) but is
        # never trained or saved as a learnable weight.
        causal_mask = torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            return_attn: if True, also return the post-softmax attention
                weights (B, n_heads, T, T), post-dropout -- used only by the
                attention-analysis toolkit (heatmaps, entropy, mean
                attention distance), never during training. Adds no branch
                to the actual computation, only to what gets returned, so
                training behavior (including RNG consumption) is identical
                either way.
        """
        B, T, d_model = x.shape

        qkv = self.qkv_proj(x)  # (B, T, 3*d_model)
        q, k, v = qkv.chunk(3, dim=-1)  # each (B, T, d_model)

        # (B, T, d_model) -> (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, n_heads, T, T).
        # The 1/sqrt(head_dim) scaling keeps the pre-softmax logits' variance
        # roughly constant regardless of head_dim -- without it, larger head
        # dimensions would produce larger dot products, pushing softmax into
        # a near-one-hot regime with vanishingly small gradients.
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Additive causal mask: -inf on future positions so softmax assigns
        # them zero probability, 0 (no change) on allowed positions.
        scores = scores.masked_fill(self.causal_mask[:T, :T], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = attn @ v  # (B, n_heads, T, head_dim)

        # (B, n_heads, T, head_dim) -> (B, T, n_heads, head_dim) -> (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, d_model)
        out = self.out_proj(out)
        out = self.resid_dropout(out)

        if return_attn:
            return out, attn
        return out


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """One pre-norm decoder block: attention sublayer + FFN sublayer, each
    wrapped in its own residual connection around a LayerNorm'd input."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, max_seq_len: int, dropout: float, attn_dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_seq_len, attn_dropout, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(
        self, x: torch.Tensor, return_attn: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_attn:
            attn_out, attn_weights = self.attn(self.ln1(x), return_attn=True)
            x = x + attn_out
            x = x + self.ffn(self.ln2(x))
            return x, attn_weights
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerLM(nn.Module):
    """Decoder-only GPT-style language model.

    Forward pass: token embedding + positional embedding -> embedding dropout
    -> N transformer blocks -> final LayerNorm -> linear head (tied with the
    token embedding matrix) -> next-token logits.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 8,
        n_heads: int = 8,
        d_ff: int = 1536,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        use_pos_emb: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.use_pos_emb = use_pos_emb

        self.token_emb = nn.Embedding(vocab_size, d_model)
        # The optional-bonus ablation removes positional information entirely:
        # with `use_pos_emb=False` no position table is created at all (rather
        # than being created and zeroed), so the ablated model genuinely has
        # no parameter encoding position and cannot learn one. Defaults to
        # True so every existing checkpoint, config and test is unaffected.
        #
        # What remains without it: the causal mask still prevents attending to
        # future tokens, so the model is not fully permutation-invariant --
        # position t sees a strictly larger prefix than position t-1. But
        # within that prefix the attention scores depend only on token content,
        # not on where a token sits, so the model cannot distinguish two
        # orderings of the same bag of preceding tokens. Word order is
        # therefore unrecoverable, which is exactly what the ablation is meant
        # to demonstrate.
        self.pos_emb = nn.Embedding(max_seq_len, d_model) if use_pos_emb else None
        self.emb_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, max_seq_len, dropout, attn_dropout) for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)

        # Output head tied to the input token embedding matrix: both are a
        # (vocab_size, d_model) table, so reusing it as the output projection
        # (logits = h @ token_emb.weight.T) saves vocab_size * d_model
        # parameters (here ~4.1M) that a separate untied head would need,
        # while also acting as a mild regularizer tying input/output spaces.
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor | None = None):
        """
        Args:
            input_ids: (B, T) token ids, T <= max_seq_len.
            targets: optional (B, T) next-token ids for computing the causal
                LM cross-entropy loss.

        Returns:
            logits: (B, T, vocab_size)
            loss: scalar cross-entropy loss if targets is given, else None.
        """
        B, T = input_ids.shape
        assert T <= self.max_seq_len, (
            f"sequence length {T} exceeds max_seq_len {self.max_seq_len}; "
            "the causal mask is precomputed to this size"
        )

        x = self.token_emb(input_ids)
        if self.pos_emb is not None:
            positions = torch.arange(T, device=input_ids.device).unsqueeze(0)  # (1, T)
            x = x + self.pos_emb(positions)
        x = self.emb_dropout(x)

        for block in self.blocks:
            x = block(x)
        x = self.final_ln(x)

        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def forward_with_attention(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Forward pass that also returns every block's attention weights,
        for the attention-analysis toolkit (heatmaps, entropy, mean
        attention distance). Not used during training -- kept as a separate
        method rather than a flag on `forward` so the training path's
        forward pass is untouched by this at all, and wrapped in
        `torch.no_grad()` since attention analysis is always inference-only.

        Args:
            input_ids: (B, T) token ids, T <= max_seq_len.

        Returns:
            logits: (B, T, vocab_size)
            attn_weights: list of length n_layers, each (B, n_heads, T, T) --
                post-softmax, post-dropout attention weights for that block.
        """
        B, T = input_ids.shape
        assert T <= self.max_seq_len, (
            f"sequence length {T} exceeds max_seq_len {self.max_seq_len}; "
            "the causal mask is precomputed to this size"
        )

        x = self.token_emb(input_ids)
        if self.pos_emb is not None:
            positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
            x = x + self.pos_emb(positions)
        x = self.emb_dropout(x)

        attn_weights = []
        for block in self.blocks:
            x, weights = block(x, return_attn=True)
            attn_weights.append(weights)
        x = self.final_ln(x)

        logits = self.lm_head(x)
        return logits, attn_weights

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters, excluding double-counting of tied weights."""
        if trainable_only:
            params = (p for p in self.parameters() if p.requires_grad)
        else:
            params = self.parameters()
        seen = set()
        total = 0
        for p in params:
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        greedy: bool = False,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate `max_new_tokens` continuation tokens.

        Args:
            input_ids: (B, T) prompt token ids.
            temperature: softmax temperature; ignored if greedy=True.
            greedy: if True, take argmax at each step instead of sampling.
            eos_id: if given, stop early (per-sequence) once this id is generated.
        """
        self.eval()
        device = input_ids.device
        generated = input_ids
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            context = generated[:, -self.max_seq_len :]
            logits, _ = self.forward(context)
            next_logits = logits[:, -1, :]  # (B, vocab_size)

            if greedy:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            if eos_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(1), torch.full_like(next_token, eos_id), next_token
                )
                finished = finished | (next_token.squeeze(1) == eos_id)

            generated = torch.cat([generated, next_token], dim=1)

            if eos_id is not None and finished.all():
                break

        return generated
