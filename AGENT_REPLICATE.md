# Agent Replication Guide: `moe-from-scratch`

Exact steps to verify and reproduce the 3-way Dense vs. Broken MoE vs. Modern MoE race on FineWeb-Edu.

## Prerequisites & Hardware

- **Local unit tests:** Python 3.10+, CPU only, PyTorch.
- **Full GPU race:** 1× NVIDIA Tesla T4 (16 GB VRAM) or better (Colab T4 / L4 / A100). Peak VRAM: `5.54 GB`. Auto-detects `fp16` / `bf16`.

## Environment Setup

```bash
pip install -q torch numpy tiktoken datasets
```

(`train_race.py` also auto-installs `tiktoken` and `datasets` if missing.)

## Local Verification (CPU)

Run the sanity tests (verifies exact `16.28M` active-parameter match, gradient flow, and load-balancing tax spike on forced collapse):

```bash
python test_model.py
```

Smoke-test the streaming FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`) tokenizer and binary packer:

```bash
python data.py
```

## Full GPU Experiment

Run the self-contained 3-way race (Dense Baseline, Broken MoE `aux_loss_coef=0.0`, Modern MoE `aux_loss_coef=0.02`, seed `42`):

```bash
python train_race.py
```

## Key File Map

- `model.py` — `Dense` and `ModernMoEFFN` architectures (`RMSNorm`, `RoPE`, `SwiGLU`, 1 Shared + 8 Top-2 Routed Experts, load-balancing auxiliary loss).
- `test_model.py` — CPU unit tests for active-param parity, gradients, and collapse tax.
- `data.py` — Streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`), tokenizes with GPT-2 BPE (`tiktoken`), caches `uint16` `.bin` arrays.
- `train_race.py` — Self-contained Colab/GPU training race script.
- `results.json` & `results.html` — Saved metrics and interactive training-step dashboard showing expert load balance over time.
- `dense_vs_moe_layers.png`, `ffn_vs_swiglu.png` — Architecture diagrams used in `README.md`.
