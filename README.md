# Mixture-of-Experts (MoE) From Scratch

## For Humans

A DeepSeekMoE / Gemma-4 style Mixture-of-Experts Transformer built from scratch and raced against an active-compute-matched Dense baseline on **12M FineWeb-Edu tokens**.

### The Idea

A dense model wakes up 100% of its weights for every word. Modern MoE swaps only the FFN block for **1 always-on Shared Expert** (common grammar) plus **8 small routed experts**, waking only the **Top-2** per token.

![Dense vs Modern MoE Transformer Layer](dense_vs_moe_layers.png)

Each expert uses **SwiGLU**, splitting the FFN into a signal wire multiplied by a smooth gate wire:

![Old FFN vs SwiGLU](ffn_vs_swiglu.png)

### Headline Results (Tesla T4 · 12M FineWeb-Edu Tokens · 500K Val)

All three models used seed `42`, identical token order, and `16.28M` active parameters per token.

| Model | Total / Active | Val Loss | Unseen PPL | Expert Load | Speed (T4) |
|---|---:|---:|---:|---|---:|
| **Dense Baseline** | 16.28M / 16.28M | 5.7777 | 323.0 | 100% dense | 49.5k tok/s |
| **Broken MoE (`tax=0`)** | 21.00M / 16.28M | 5.7551 | 315.8 | 2.2%–23.4% | 38.8k tok/s |
| **Modern MoE (`tax=0.02`)** | 21.00M / 16.28M | **5.7256** | **306.6** | **11.7%–13.7%** | 39.1k tok/s |

- **More accurate at equal active compute:** Modern MoE beat Dense at every checkpoint and matched Dense's final loss in 18% fewer tokens (`9.8M` vs `12M`).
- **Load-balancing tax stops collapse:** Without it, two experts grabbed `44.4%` of tokens while Expert #7 starved at `2.2%`. With `tax = 0.02`, all 8 stayed near the `12.5%` target.
- **Why labs write custom kernels:** A readable Python loop over 8 experts ran ~21% slower than Dense despite identical active FLOPs.

## For Agents

Want to set up the environment, run the unit tests, or reproduce the 3-way GPU race?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
