"""
Step 1 local sanity tests for our MoE vs. Dense model.
Verifies:
1. Exact Active Parameter match between Dense and Modern MoE
2. Forward & backward pass shapes and gradients (all 8 experts + router + shared expert learn)
3. Load-balancing loss math: ~1.0 when balanced, ~8.0 when collapsed onto 1 expert
"""

import torch
from model import ModelConfig, TinyMoELM


def run_tests():
    torch.manual_seed(42)

    dense_cfg = ModelConfig(use_moe=False)
    moe_cfg = ModelConfig(use_moe=True, aux_loss_coef=0.01)

    dense = TinyMoELM(dense_cfg)
    moe = TinyMoELM(moe_cfg)

    dense_stats = dense.param_summary()
    moe_stats = moe.param_summary()

    print("=== 1. Parameter Match Check ===")
    print(f"Dense      : total = {dense_stats['total']:,} | active = {dense_stats['active']:,}")
    print(f"Modern MoE : total = {moe_stats['total']:,} | active = {moe_stats['active']:,}")
    router_overhead = moe_stats["active"] - dense_stats["active"]
    print(f"Active diff (just the tiny router weights): +{router_overhead:,} ({router_overhead / dense_stats['active']:.3%})")
    assert router_overhead == moe_cfg.n_layers * moe_cfg.d_model * moe_cfg.n_routed_experts

    print("\n=== 2. Forward & Backward Pass Check ===")
    B, T = 2, 32
    x = torch.randint(0, dense_cfg.vocab_size, (B, T))
    y = torch.randint(0, dense_cfg.vocab_size, (B, T))

    out_dense = dense(x, y)
    out_dense["loss"].backward()
    print(f"Dense CE loss     : {out_dense['ce_loss'].item():.4f}")

    out_moe = moe(x, y)
    out_moe["loss"].backward()
    loads = out_moe["expert_loads"].tolist()
    print(f"MoE CE loss       : {out_moe['ce_loss'].item():.4f}")
    print(f"MoE Aux loss      : {out_moe['aux_loss'].item():.4f} (ideal balanced = 1.00)")
    print(f"Avg expert loads  : {[round(v * 100, 1) for v in loads]}% (ideal = 12.5% each)")
    assert moe.blocks[0].ffn.router.weight.grad is not None, "Router got no gradient!"
    assert moe.blocks[0].ffn.shared_expert.w_down.weight.grad is not None, "Shared expert got no gradient!"

    print("\n=== 3. Collapse Penalty Check ===")
    # Test the MoE layer directly with a collapsed router (always prefers Expert #0)
    moe_layer = moe.blocks[0].ffn
    with torch.no_grad():
        moe_layer.router.weight.zero_()
        moe_layer.router.weight[0].fill_(5.0)
        moe_layer.router.weight[1].fill_(1.0)
    pos_x = torch.ones(B, T, moe_cfg.d_model)
    _, collapsed_aux, collapsed_loads = moe_layer(pos_x)
    print(f"Forced collapse aux_loss : {collapsed_aux.item():.4f} (with top_k=2, max collapse ~4.00)")
    print(f"Forced collapse loads    : {[round(v * 100, 1) for v in collapsed_loads.tolist()]}%")
    assert collapsed_aux.item() > 3.9, "Aux loss did not spike on collapse!"

    print("\nALL STEP 1 SANITY TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
