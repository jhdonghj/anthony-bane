#!/usr/bin/env python3
"""
Exact RTX 5090 BF16 + torch.compile Speed & Peak VRAM Micro-Benchmark for E2E v3 (T=48).
Measures forward+backward+HybridMuonAdamW step latency and peak VRAM (including ~420 MB rollout buffer
and EMA model) across presets (baseline_ad256, v3_d256, v3_d384, v3_d512) and microbatch sizes (512, 1024, 2048).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

from sts2.env.vec_env import E2Ev3VectorEnv
from sts2.model.transformer import E2Ev3EntityTransformer, E2Ev3ModelConfig
from sts2.train.muon import HybridMuonAdamW, split_muon_adamw_params
from sts2.train.ppo import _ppo_v3_loss_impl


def bench_one(preset: str, microbatch: int, device: torch.device, n_iters: int = 30) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg = E2Ev3ModelConfig.from_preset(preset)
    model = E2Ev3EntityTransformer(cfg).to(device)
    ema = copy.deepcopy(model).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    mu_p, ad_p = split_muon_adamw_params(model)
    opt = HybridMuonAdamW(mu_p, ad_p, lr=2e-4, use_fused_adamw=True)
    compiled_model = torch.compile(model)
    compiled_loss = torch.compile(_ppo_v3_loss_impl)

    env = E2Ev3VectorEnv(n_envs=min(microbatch, 256), seed=42, ascension=10, auto_reset=True, emit_priv=True)
    obs_raw = env.refresh_obs()
    rep = (microbatch + obs_raw["globals"].shape[0] - 1) // obs_raw["globals"].shape[0]

    def mk(k: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        t = obs_raw[k]
        t = t.repeat([rep] + [1] * (t.ndim - 1))[:microbatch]
        if dtype is not None:
            t = t.to(dtype)
        return t.to(device)

    mg = mk("globals", torch.bfloat16)
    mrl = mk("relics", torch.uint8)
    mat = mk("act_types", torch.uint8)
    mae = mk("act_eids", torch.int16)
    maf = mk("act_feats", torch.bfloat16)
    mde = mk("deck_eids", torch.int16)
    mdc = mk("deck_counts", torch.uint8)
    mdm = mk("deck_meta", torch.uint8)
    mre = mk("relic_eids", torch.int16)
    mppi = mk("p_pwr_ids", torch.int16)
    mppa = mk("p_pwr_amts", torch.int16)
    mept = mk("e_pwr_tok", torch.uint8)
    mepi = mk("e_pwr_ids", torch.int16)
    mepa = mk("e_pwr_amts", torch.int16)
    mcm = mk("cand_mask", torch.uint8)
    mcs = mk("cand_src", torch.uint8)
    mcd = mk("cand_dst", torch.uint8)
    mcsem = mk("cand_sem", torch.uint8)
    mcf = mk("cand_feats", torch.bfloat16)
    mmc_u8 = mk("is_macro", torch.uint8)
    mpg = mk("priv_globals", torch.bfloat16)
    mptt = mk("priv_tok_types", torch.uint8)
    mpte = mk("priv_tok_eids", torch.int16)
    mptf = mk("priv_tok_feats", torch.bfloat16)
    m_hp = (torch.rand(microbatch, device=device) >= 0.5).float()

    mac = torch.zeros(microbatch, dtype=torch.long, device=device)
    mlp = torch.zeros(microbatch, dtype=torch.float32, device=device)
    madv = torch.randn(microbatch, dtype=torch.float32, device=device)
    mrw = torch.rand(microbatch, dtype=torch.float32, device=device)
    mrm = torch.rand(microbatch, dtype=torch.float32, device=device)
    mrc = torch.rand(microbatch, dtype=torch.float32, device=device)
    mhpt = torch.rand(microbatch, dtype=torch.float32, device=device)
    mhpm = torch.ones(microbatch, dtype=torch.float32, device=device)
    mpr = torch.zeros(microbatch, dtype=torch.float32, device=device)
    mmc = mmc_u8.float()
    ent_c = torch.tensor(0.003, device=device)
    ent_m = torch.tensor(0.015, device=device)
    inv_a = torch.tensor(1.0, device=device)
    aux_c = 0.25 if cfg.use_aux_hp else 0.0

    # Warmup compile + CUDA graphs
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, vw, vm, vc, ahp = compiled_model(
                mg, mrl, mat, mae, maf, mde, mdc, mdm, mre,
                mppi, mppa, mept, mepi, mepa,
                mcm, mcs, mcd, mcsem, mcf, mmc_u8,
                mpg, mptt, mpte, mptf, m_hp,
            )
        loss, *_ = compiled_loss(
            logits, vw, vm, vc, ahp, mac, mlp, madv, mrw, mrm, mrc, mhpt, mhpm, mpr, mmc,
            0.2, 0.5, aux_c, ent_c, ent_m, inv_a,
            cfg.mile_min, cfg.mile_max, cfg.mile_bins, cfg.combat_min, cfg.combat_max, cfg.combat_bins,
        )
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, vw, vm, vc, ahp = compiled_model(
                mg, mrl, mat, mae, maf, mde, mdc, mdm, mre,
                mppi, mppa, mept, mepi, mepa,
                mcm, mcs, mcd, mcsem, mcf, mmc_u8,
                mpg, mptt, mpte, mptf, m_hp,
            )
        loss, *_ = compiled_loss(
            logits, vw, vm, vc, ahp, mac, mlp, madv, mrw, mrm, mrc, mhpt, mhpm, mpr, mmc,
            0.2, 0.5, aux_c, ent_c, ent_m, inv_a,
            cfg.mile_min, cfg.mile_max, cfg.mile_bins, cfg.combat_min, cfg.combat_max, cfg.combat_bins,
        )
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # Rollout inference benchmark (512 envs/rank)
    compiled_model.eval()
    with torch.no_grad():
        for _ in range(3):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                compiled_model(
                    mg[:512], mrl[:512], mat[:512], mae[:512], maf[:512], mde[:512], mdc[:512], mdm[:512], mre[:512],
                    mppi[:512], mppa[:512], mept[:512], mepi[:512], mepa[:512],
                    mcm[:512], mcs[:512], mcd[:512], mcsem[:512], mcf[:512], mmc_u8[:512],
                    mpg[:512], mptt[:512], mpte[:512], mptf[:512], m_hp[:512],
                )
        torch.cuda.synchronize()
        tr0 = time.perf_counter()
        for _ in range(30):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                compiled_model(
                    mg[:512], mrl[:512], mat[:512], mae[:512], maf[:512], mde[:512], mdc[:512], mdm[:512], mre[:512],
                    mppi[:512], mppa[:512], mept[:512], mepi[:512], mepa[:512],
                    mcm[:512], mcs[:512], mcd[:512], mcsem[:512], mcf[:512], mmc_u8[:512],
                    mpg[:512], mptt[:512], mpte[:512], mptf[:512], m_hp[:512],
                )
        torch.cuda.synchronize()
        fwd_512_ms = (time.perf_counter() - tr0) * 1000.0 / 30.0

    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    # Add ~0.42 GB rollout buffer + ~0.5 GB CUDA context overhead estimate
    est_train_vram_gb = peak_gb + 0.42 + 0.50
    # 2 PPO epochs over 65,536 samples/rank = 131,072 samples/rank
    est_opt_s = (131072.0 / microbatch) * (dt_ms / 1000.0)
    est_roll_s = 128.0 * (fwd_512_ms / 1000.0) + 0.20
    est_sps_8gpu = 524288.0 / (est_opt_s + est_roll_s)

    env.close()
    del model, ema, opt, compiled_model, compiled_loss
    torch.cuda.empty_cache()

    return {
        "preset": preset,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_params": n_params,
        "microbatch": microbatch,
        "step_ms": round(dt_ms, 2),
        "fwd512_ms": round(fwd_512_ms, 2),
        "peak_alloc_gb": round(peak_gb, 2),
        "est_total_vram_gb": round(est_train_vram_gb, 2),
        "est_opt_s": round(est_opt_s, 2),
        "est_roll_s": round(est_roll_s, 2),
        "est_sps_8gpu": int(est_sps_8gpu),
    }


def main() -> None:
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(device)} | PyTorch {torch.__version__}", flush=True)
    rows = []
    configs = [
        ("baseline_ad256", 512),
        ("baseline_ad256", 1024),
        ("v3_d256", 512),
        ("v3_d256", 1024),
        ("v3_d256", 2048),
        ("v3_d384", 512),
        ("v3_d384", 1024),
        ("v3_d384", 2048),
        ("v3_d512", 512),
        ("v3_d512", 1024),
    ]
    for preset, mb in configs:
        r = bench_one(preset, mb, device)
        rows.append(r)
        print(
            f"{r['preset']:15s} mb={r['microbatch']:4d} params={r['n_params']:>10,} | "
            f"step={r['step_ms']:5.2f}ms fwd512={r['fwd512_ms']:4.2f}ms | "
            f"peak={r['peak_alloc_gb']:4.2f}G (est_tot={r['est_total_vram_gb']:4.2f}G) | "
            f"est_opt={r['est_opt_s']:4.2f}s est_roll={r['est_roll_s']:4.2f}s est_8GPU_SPS={r['est_sps_8gpu']:>7,}",
            flush=True,
        )
    out_p = ROOT / "logs" / "bench_v3_5090.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
