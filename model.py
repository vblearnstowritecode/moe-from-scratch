"""
Day 12: Modern Mixture-of-Experts (DeepSeekMoE / Gemma-4 style) from scratch.

Readable, minimal implementation with:
- RMSNorm + RoPE + Causal Self-Attention
- SwiGLU Experts
- Modern MoE block: 1 Shared Expert (always on) + N Fine-Grained Routed Experts (Top-K)
- Load-Balancing Auxiliary Loss (prevents Expert Collapse)
- Matching Dense baseline with the EXACT same active parameters per token
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    max_seq_len: int = 256
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6

    # Expert sizing:
    # - Modern MoE runs (n_shared_experts + top_k) mini-experts per token.
    # - Dense runs 1 big FFN with width = (n_shared_experts + top_k) * d_expert.
    # This guarantees Dense and MoE have the EXACT same active FFN weights per token!
    d_expert: int = 384
    use_moe: bool = True
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    top_k: int = 2
    aux_loss_coef: float = 0.01


class RMSNorm(nn.Module):
    """Simple modern normalization (used in Llama, Gemma, DeepSeek)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0):
    """Precompute cosine and sine tables for Rotary Position Embeddings (RoPE)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate Q or K vectors by their token position (V stays untouched)."""
    # x shape: (B, n_heads, T, head_dim)
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim // 2)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class SwiGLUExpert(nn.Module):
    """One SwiGLU feed-forward expert (used for Dense, Shared, and Routed experts)."""

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernMoEFFN(nn.Module):
    """
    DeepSeekMoE / Gemma-4 style MoE layer:
    - 1 always-on Shared Expert ("the plumbing" for common grammar/facts)
    - N Fine-Grained Routed Experts, waking Top-K per token
    - Load-Balancing Loss so no single expert hogs all the tokens
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k

        # Shared expert(s): always run on every token
        self.shared_expert = (
            SwiGLUExpert(cfg.d_model, cfg.n_shared_experts * cfg.d_expert)
            if cfg.n_shared_experts > 0
            else None
        )

        # Router: tiny linear layer that scores each of the N routed experts
        self.router = nn.Linear(cfg.d_model, self.n_routed, bias=False)

        # Routed specialists: N small SwiGLU experts
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.d_expert) for _ in range(self.n_routed)]
        )

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        flat_x = x.view(-1, C)  # (N_tokens, C)
        n_tokens = flat_x.size(0)

        # 1. Router scores every expert for every token
        logits = self.router(flat_x)                    # (N_tokens, n_routed)
        probs = F.softmax(logits, dim=-1)               # (N_tokens, n_routed)

        # 2. Pick Top-K experts per token and re-normalize their blend weights
        topk_weights, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # 3. Load-Balancing Loss (Switch / DeepSeek formula):
        #    f_i = fraction of token slots routed to expert i
        #    P_i = average router probability assigned to expert i
        #    aux_loss = n_routed * sum(f_i * P_i)
        #    Perfect balance -> 1.0; Total collapse onto 1 expert -> n_routed (8.0)
        one_hot = F.one_hot(topk_idx, num_classes=self.n_routed).float()  # (N_tokens, top_k, n_routed)
        expert_load = one_hot.mean(dim=(0, 1))  # fraction of routed slots per expert (sums to 1)
        mean_prob = probs.mean(dim=0)           # average router probability per expert (sums to 1)
        aux_loss = self.n_routed * torch.sum(expert_load * mean_prob)

        # 4. Run each routed expert ONLY on the tokens assigned to it
        routed_out = torch.zeros_like(flat_x)
        for expert_id, expert in enumerate(self.experts):
            token_mask, slot_idx = torch.where(topk_idx == expert_id)
            if token_mask.numel() == 0:
                continue
            expert_in = flat_x[token_mask]
            expert_out = expert(expert_in)
            weights = topk_weights[token_mask, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_mask, expert_out * weights)

        # 5. Add the always-on Shared Expert ("the plumbing")
        if self.shared_expert is not None:
            routed_out = routed_out + self.shared_expert(flat_x)

        return routed_out.view(B, T, C), aux_loss, expert_load.detach()


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.use_moe = cfg.use_moe

        if cfg.use_moe:
            self.ffn = ModernMoEFFN(cfg)
        else:
            # Dense FFN width matches (shared + top_k) * d_expert for an exact active-param tie!
            dense_hidden = (cfg.n_shared_experts + cfg.top_k) * cfg.d_expert
            self.ffn = SwiGLUExpert(cfg.d_model, dense_hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        x = x + self.attn(self.norm1(x), cos, sin)
        if self.use_moe:
            ffn_out, aux_loss, expert_load = self.ffn(self.norm2(x))
            return x + ffn_out, aux_loss, expert_load
        else:
            return x + self.ffn(self.norm2(x)), None, None


class TinyMoELM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying (standard in GPT / Gemma)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        x = self.tok_emb(idx)
        aux_losses = []
        loads = []

        for block in self.blocks:
            x, aux_loss, expert_load = block(x, self.rope_cos, self.rope_sin)
            if aux_loss is not None:
                aux_losses.append(aux_loss)
                loads.append(expert_load)

        logits = self.lm_head(self.norm_f(x))

        ce_loss = None
        total_loss = None
        mean_aux_loss = torch.tensor(0.0, device=idx.device)
        mean_loads = None

        if aux_losses:
            mean_aux_loss = torch.stack(aux_losses).mean()
            mean_loads = torch.stack(loads).mean(dim=0)  # avg load per expert across layers

        if targets is not None:
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            total_loss = ce_loss + self.cfg.aux_loss_coef * mean_aux_loss

        return {
            "logits": logits,
            "loss": total_loss,
            "ce_loss": ce_loss,
            "aux_loss": mean_aux_loss,
            "expert_loads": mean_loads,
        }

    def param_summary(self) -> dict:
        """Return exact total vs. active parameters per token (excluding duplicate tied weights)."""
        total_params = sum(p.numel() for p in self.parameters())
        if not self.cfg.use_moe:
            return {"total": total_params, "active": total_params}

        # Subtract the (n_routed - top_k) sleeping routed experts per layer
        one_expert_params = sum(p.numel() for p in self.blocks[0].ffn.experts[0].parameters())
        sleeping_per_layer = (self.cfg.n_routed_experts - self.cfg.top_k) * one_expert_params
        active_params = total_params - self.cfg.n_layers * sleeping_per_layer
        return {"total": total_params, "active": active_params}
