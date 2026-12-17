"""
Day 12: Dense vs. Broken MoE vs. Modern MoE (DeepSeekMoE / Gemma-4 style)
Pretraining race from scratch on 25M real FineWeb-Edu tokens (sample-10BT).

Self-contained script for Google Colab GPU execution.
"""

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass

# Ensure tiktoken and datasets are installed on Colab
for pkg in ("tiktoken", "datasets"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset


# ============================================================
# 1. Model Definition (DeepSeekMoE / Gemma-4 style)
# ============================================================

@dataclass
class ModelConfig:
    vocab_size: int = 50257
    max_seq_len: int = 256
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_expert: int = 256
    use_moe: bool = True
    n_shared_experts: int = 1
    n_routed_experts: int = 8
    top_k: int = 2
    aux_loss_coef: float = 0.02


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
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
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ModernMoEFFN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k
        self.shared_expert = (
            SwiGLUExpert(cfg.d_model, cfg.n_shared_experts * cfg.d_expert)
            if cfg.n_shared_experts > 0
            else None
        )
        self.router = nn.Linear(cfg.d_model, self.n_routed, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.d_expert) for _ in range(self.n_routed)]
        )

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        flat_x = x.view(-1, C)

        logits = self.router(flat_x)
        probs = F.softmax(logits.float(), dim=-1)

        topk_weights, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).to(flat_x.dtype)

        one_hot = F.one_hot(topk_idx, num_classes=self.n_routed).float()
        expert_load = one_hot.mean(dim=(0, 1))
        mean_prob = probs.mean(dim=0)
        aux_loss = self.n_routed * torch.sum(expert_load * mean_prob)

        routed_out = torch.zeros_like(flat_x)
        for expert_id, expert in enumerate(self.experts):
            token_mask, slot_idx = torch.where(topk_idx == expert_id)
            if token_mask.numel() == 0:
                continue
            expert_out = expert(flat_x[token_mask])
            weights = topk_weights[token_mask, slot_idx].unsqueeze(-1)
            routed_out.index_add_(0, token_mask, (expert_out * weights).to(routed_out.dtype))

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
            dense_hidden = (cfg.n_shared_experts + cfg.top_k) * cfg.d_expert
            self.ffn = SwiGLUExpert(cfg.d_model, dense_hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        x = x + self.attn(self.norm1(x), cos, sin)
        if self.use_moe:
            ffn_out, aux_loss, expert_load = self.ffn(self.norm2(x))
            return x + ffn_out, aux_loss, expert_load
        return x + self.ffn(self.norm2(x)), None, None


class TinyMoELM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.d_model // cfg.n_heads, cfg.max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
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
        mean_aux_loss = torch.stack(aux_losses).mean() if aux_losses else torch.tensor(0.0, device=idx.device)
        mean_loads = torch.stack(loads).mean(dim=0) if loads else None

        ce_loss = None
        total_loss = None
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
        total_params = sum(p.numel() for p in self.parameters())
        if not self.cfg.use_moe:
            return {"total": total_params, "active": total_params}
        one_expert_params = sum(p.numel() for p in self.blocks[0].ffn.experts[0].parameters())
        sleeping = (self.cfg.n_routed_experts - self.cfg.top_k) * one_expert_params
        return {"total": total_params, "active": total_params - self.cfg.n_layers * sleeping}


# ============================================================
# 2. FineWeb-Edu Streaming Data Prep
# ============================================================

def prepare_fineweb_edu(out_dir="data_fineweb_edu", train_tokens=25_000_000, val_tokens=1_000_000):
    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, f"train_{train_tokens}.bin")
    val_path = os.path.join(out_dir, f"val_{val_tokens}.bin")
    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"[data] Using cached FineWeb-Edu binaries in {out_dir}")
        return train_path, val_path

    t0 = time.time()
    print(f"[data] Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...")
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    total_needed = train_tokens + val_tokens
    buf = np.empty(total_needed, dtype=np.uint16)
    pos = 0
    docs = 0
    for row in ds:
        ids = enc.encode_ordinary(row["text"])
        ids.append(eot)
        n = min(len(ids), total_needed - pos)
        buf[pos : pos + n] = ids[:n]
        pos += n
        docs += 1
        if pos >= total_needed:
            break

    buf[:val_tokens].tofile(val_path)
    buf[val_tokens:total_needed].tofile(train_path)
    print(f"[data] Tokenized {docs:,} docs ({total_needed:,} tokens) in {time.time() - t0:.1f}s")
    return train_path, val_path


# ============================================================
# 3. Training & Evaluation Loop
# ============================================================

def get_batch(data: np.ndarray, step: int, batch_size: int, seq_len: int, device: torch.device):
    # Deterministic non-overlapping sequential slices so every model sees identical tokens
    tokens_per_step = batch_size * seq_len
    start = (step * tokens_per_step) % (len(data) - tokens_per_step - 1)
    chunk = data[start : start + tokens_per_step + 1].astype(np.int64)
    x = torch.from_numpy(chunk[:-1]).view(batch_size, seq_len).to(device, non_blocking=True)
    y = torch.from_numpy(chunk[1:]).view(batch_size, seq_len).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate(model: TinyMoELM, val_data: np.ndarray, batch_size: int, seq_len: int, device: torch.device, amp_dtype, n_batches: int = 40):
    model.eval()
    losses = []
    loads_acc = []
    aux_acc = []
    for i in range(n_batches):
        x, y = get_batch(val_data, i, batch_size, seq_len, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(x, y)
        losses.append(out["ce_loss"].item())
        if out["expert_loads"] is not None:
            loads_acc.append(out["expert_loads"].cpu().numpy())
            aux_acc.append(out["aux_loss"].item())
    model.train()
    mean_loads = np.mean(loads_acc, axis=0).tolist() if loads_acc else None
    mean_aux = float(np.mean(aux_acc)) if aux_acc else 0.0
    return float(np.mean(losses)), mean_aux, mean_loads


@torch.no_grad()
def generate_sample(model: TinyMoELM, enc, prompt: str, device: torch.device, amp_dtype, max_new: int = 48):
    model.eval()
    ids = enc.encode_ordinary(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new):
        idx_cond = idx[:, -model.cfg.max_seq_len :]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(idx_cond)["logits"][:, -1, :]
        # Top-k sampling (k=20, temp=0.8) for clean readable continuation
        logits = logits / 0.8
        v, _ = torch.topk(logits, 20)
        logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits.float(), dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    model.train()
    return enc.decode(idx[0].tolist())


def train_one_model(
    name: str,
    cfg: ModelConfig,
    train_data: np.ndarray,
    val_data: np.ndarray,
    device: torch.device,
    enc,
    amp_dtype,
    batch_size: int = 32,
    seq_len: int = 256,
    total_steps: int = 1465,
    eval_every: int = 150,
    max_lr: float = 8e-4,
    warmup_steps: int = 100,
):
    print(f"\n============================================================")
    print(f"Starting Run: {name}")
    print(f"============================================================")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats(device)

    model = TinyMoELM(cfg).to(device)
    stats = model.param_summary()
    print(f"[{name}] Total params: {stats['total']:,} | Active params: {stats['active']:,} | aux_coef={cfg.aux_loss_coef}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    def get_lr(step):
        if step < warmup_steps:
            return max_lr * (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max_lr * 0.1 + 0.5 * (max_lr - max_lr * 0.1) * (1.0 + math.cos(math.pi * progress))

    history = []
    t_start = time.time()

    # Step 0 baseline eval
    v_loss, v_aux, v_loads = evaluate(model, val_data, batch_size, seq_len, device, amp_dtype)
    history.append({
        "step": 0,
        "tokens": 0,
        "val_loss": round(v_loss, 4),
        "val_ppl": round(math.exp(min(v_loss, 20.0)), 2),
        "aux_loss": round(v_aux, 4),
        "expert_loads": [round(x * 100, 2) for x in v_loads] if v_loads else None,
    })
    print(f"[{name}] step    0 | val_loss={v_loss:.4f} | ppl={math.exp(min(v_loss,20)):.1f}")

    model.train()
    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_data, step - 1, batch_size, seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(x, y)
            loss = out["loss"]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % eval_every == 0 or step == total_steps:
            elapsed = time.time() - t_start
            tokens_seen = step * batch_size * seq_len
            tok_per_sec = tokens_seen / elapsed
            v_loss, v_aux, v_loads = evaluate(model, val_data, batch_size, seq_len, device, amp_dtype)
            entry = {
                "step": step,
                "tokens": tokens_seen,
                "val_loss": round(v_loss, 4),
                "val_ppl": round(math.exp(min(v_loss, 20.0)), 2),
                "aux_loss": round(v_aux, 4),
                "expert_loads": [round(x * 100, 2) for x in v_loads] if v_loads else None,
            }
            history.append(entry)
            load_str = ""
            if v_loads:
                lo, hi = min(v_loads) * 100, max(v_loads) * 100
                load_str = f" | aux={v_aux:.2f} | load=[{lo:.1f}%..{hi:.1f}%]"
            print(
                f"[{name}] step {step:4d}/{total_steps} | tok={tokens_seen/1e6:5.2f}M | "
                f"val_loss={v_loss:.4f} | ppl={math.exp(min(v_loss,20)):6.1f} | "
                f"{tok_per_sec/1e3:5.1f}k tok/s{load_str}"
            )

    total_time = time.time() - t_start
    total_tokens = total_steps * batch_size * seq_len
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    torch.manual_seed(123)
    sample_prompt = "The Earth revolves around the Sun because"
    sample_text = generate_sample(model, enc, sample_prompt, device, amp_dtype)
    print(f"[{name}] Sample: {sample_text[:220]!r}")

    del model, optimizer
    torch.cuda.empty_cache()

    return {
        "name": name,
        "use_moe": cfg.use_moe,
        "aux_loss_coef": cfg.aux_loss_coef if cfg.use_moe else 0.0,
        "total_params": stats["total"],
        "active_params": stats["active"],
        "train_tokens": total_tokens,
        "elapsed_sec": round(total_time, 1),
        "tokens_per_sec": round(total_tokens / total_time, 0),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "final_val_loss": history[-1]["val_loss"],
        "final_val_ppl": history[-1]["val_ppl"],
        "final_aux_loss": history[-1]["aux_loss"],
        "final_expert_loads": history[-1]["expert_loads"],
        "history": history,
        "sample_prompt": sample_prompt,
        "sample_text": sample_text,
    }


def main():
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    # T4 (sm_75) uses fp16 Tensor Cores; Ampere+ uses bf16
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[env] PyTorch {torch.__version__} | Device: {gpu_name} | AMP: {amp_dtype}")

    train_path, val_path = prepare_fineweb_edu(
        out_dir="data_fineweb_edu",
        train_tokens=12_500_000,
        val_tokens=500_000,
    )
    train_data = np.fromfile(train_path, dtype=np.uint16)
    val_data = np.fromfile(val_path, dtype=np.uint16)
    enc = tiktoken.get_encoding("gpt2")

    runs = [
        ("Dense Baseline", ModelConfig(use_moe=False)),
        ("Broken MoE (No Balance Tax)", ModelConfig(use_moe=True, aux_loss_coef=0.0)),
        ("Modern MoE (Shared + Balanced)", ModelConfig(use_moe=True, aux_loss_coef=0.02)),
    ]

    results = {
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "benchmark": "HuggingFaceFW/fineweb-edu (sample-10BT)",
        "train_tokens_per_model": 1465 * 32 * 256,
        "val_tokens": 500_000,
        "runs": [],
    }

    for name, cfg in runs:
        res = train_one_model(name, cfg, train_data, val_data, device, enc, amp_dtype)
        results["runs"].append(res)

    print("\nRESULTS_JSON_START")
    print(json.dumps(results))
    print("RESULTS_JSON_END")


if __name__ == "__main__":
    main()
