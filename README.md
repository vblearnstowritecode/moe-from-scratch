# Day 12: Mixture-of-Experts (MoE) From Scratch on FineWeb-Edu

Built a modern **DeepSeekMoE / Gemma-4 style** Mixture-of-Experts Transformer from scratch (`RMSNorm` + `RoPE` + `SwiGLU` + **1 Shared Expert** + **8 Fine-Grained Routed Experts**, Top-2) and raced it against an active-compute-matched **Dense** baseline and an unbalanced **Broken MoE** on **12M real `FineWeb-Edu` tokens** (`sample-10BT`).

## Why MoE Works

A dense model wakes up 100% of its weights for every single word. Modern MoE swaps **only** the FFN block for **1 always-on Shared Expert** ("the plumbing" for common grammar) plus **8 small routed experts**, waking only **Top-2** per token.

![Dense vs Modern MoE Transformer Layer](dense_vs_moe_layers.png)

Every expert uses **SwiGLU** (`w_down(SiLU(w_gate(x)) * w_up(x))`), splitting the FFN into a **Signal** wire (`w_up`) multiplied by a smooth **Volume Knob** wire (`Swish(w_gate)`):

![Old FFN vs SwiGLU](ffn_vs_swiglu.png)

## 3-Way Race Results (Tesla T4 · 12M FineWeb-Edu Tokens · 500K Unseen Val)

All three models started from the same random seed (`42`), read the exact same tokens in the exact same order, and used identical active parameters per token (~`16.3M`).

| Model | Total Params | Active Params | Final Val Loss | Unseen PPL | Expert Load Range | Speed (T4) | Peak VRAM |
|---|---:|---:|---:|---:|---|---:|---:|
| **Dense Baseline** | 16.28M | 16.28M | 5.7777 | 323.0 | N/A (100% dense) | 49.5k tok/s | 5.30 GB |
| **Broken MoE (`tax = 0`)** | 21.00M | 16.28M | 5.7551 | 315.8 | **2.2% – 23.4%** (`aux 1.65`) | 38.8k tok/s | 5.54 GB |
| **Modern MoE (`Shared + tax = 0.02`)** | 21.00M | 16.28M | **5.7256** | **306.6** | **11.7% – 13.7%** (`aux 1.01`) | 39.1k tok/s | 5.54 GB |

### Three Key Takeaways

1. **Higher accuracy at the same active compute:** Modern MoE beat Dense at *every single checkpoint* from step 150 to 1,465. It reached Dense's final 12M-token loss at just **9.8M tokens** (~18% more sample-efficient).
2. **Without a load-balancing tax, experts starve:** In Broken MoE (`aux_loss_coef = 0.0`), Experts #3 and #5 grabbed **44.4%** of all tokens while Expert #7 starved at **2.2%** (>10× imbalance). Adding a `0.02` load-balancing tax locked all 8 experts neatly around the fair `12.5%` target (`11.7%–13.7%`, `aux = 1.01`).
3. **Why labs write custom GPU kernels:** Our readable Python loop over 8 experts ran **~21% slower** than Dense (`39.1k` vs. `49.5k tok/s`) despite identical active FLOPs—demonstrating live why production MoEs (DeepSeek, vLLM) use fused grouped-GEMM Triton/CUDA kernels.

## Files

- `model.py` — Clean, readable `Dense` + `ModernMoEFFN` (RMSNorm, RoPE, SwiGLU, Shared + Top-2 Routed Experts, Load-Balancing Loss).
- `test_model.py` — Local CPU sanity tests (exact active-param match, gradient flow, forced collapse tax spike).
- `data.py` — Streaming `HuggingFaceFW/fineweb-edu` (`sample-10BT`) tokenizer and binary packer.
- `train_race.py` — Self-contained GPU race script used on Colab (`fp16`/`bf16` auto-detect).
- `results.html` & `results.json` — Interactive dashboard with a training-step slider showing Expert Collapse live.

## Try It

```bash
# 1. Verify active-param tie, gradients, and collapse tax locally
python test_model.py

# 2. Smoke-test FineWeb-Edu streaming loader
python data.py

# 3. Run the full 3-way GPU race
python train_race.py
```
