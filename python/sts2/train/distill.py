#!/usr/bin/env python3
"""
Distributed Online Iterative MCTS Self-Distillation (Expert Iteration + Macro Co-Evolution PPO)
for STS2 v0.114.0 E2E v3.1 (Ascension 10, Strict No-S/L).

Architecture:
  - Every rank runs its own local batched C++20 Hybrid Planner (`libsts2_search.so`)
    powered by the continuously improving `ema_model`:
      * Layer 1: Heal-Preserving 1-Turn Exact Lethal Solver -> exact one-hot pi*
      * Layer 2: Tiered Trigger + Batched PIMC-DAG-MCTS (W8xK16, LTE-FPU, Dedup, WCent, TT,
                 LoopFF, optional Pure-NN aux_hp TB) -> world-centered pi_MCTS & V_MCTS
      * Non-searched Combat + All Macro steps -> on-policy PPO sampling for full-run co-evolution!
  - Student (`ddp_model` with BF16 AllReduce hook + HybridMuonAdamW) optimizes:
      * Expert Policy Distillation CE(pi_expert || pi_theta) on Lethal/MCTS steps
      * Clipped PPO Surrogate + Dual-Timescale GAE on Macro & confident Combat steps
      * 1-Bit Privileged Critic (V_win, V_mile, blended V_combat with V_MCTS, aux_hp)
  - Logs standard `metrics.jsonl` (train + unseen-seed 512-ep 0-ply eval) for live Dashboard tracking.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))

from sts2.env.vec_env import CHARACTER_MODE_MAP, E2Ev3VectorEnv
from sts2.env.search_env import ObsBuffersV3, load_search_v3_lib
from sts2.train.dist_utils import (
    atomic_torch_save,
    init_distributed,
    resolve_resume_path,
    strip_state_dict_prefix as _strip_prefix,
)
from sts2.model.layers import twohot_encode as encode_twohot, update_ema
from sts2.model.transformer import E2Ev3EntityTransformer, E2Ev3ModelConfig
from sts2.train.muon import HybridMuonAdamW, split_muon_adamw_params
from sts2.train.gae import (
    compute_combat_end_hp_targets,
    compute_semimdp_dual_gae,
    normalize_masked_global,
)
from sts2.eval.deterministic import run_deterministic_eval_v3


@torch.no_grad()
def teacher_forward_obs(
    model: E2Ev3EntityTransformer,
    buf: ObsBuffersV3,
    n: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_priv: bool = False,
    is_combat_end: torch.Tensor | None = None,
    leaf_hp_frac: torch.Tensor | None = None,
    need_hp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (logits_f32, v_win, v_mile, v_combat, aux_hp_for_leaf)."""
    if use_priv and buf.with_priv:
        hp_mask = (is_combat_end[:n] == 0).to(torch.float32) if is_combat_end is not None else None
        args = buf.to_device_args(n, use_priv=True, has_priv_mask=hp_mask)
    else:
        args = buf.to_device_args(n, use_priv=False)

    if amp_dtype is not None:
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits, vw_l, vm_l, vc_l, ahp_l = model(*args)
    else:
        logits, vw_l, vm_l, vc_l, ahp_l = model(*args)

    logits_f = logits.float()
    v_win = torch.sigmoid(vw_l.float())
    v_mile = (F.softmax(vm_l.float(), dim=-1) * model.mile_support).sum(dim=-1)
    v_combat = (F.softmax(vc_l.float(), dim=-1) * model.combat_support).sum(dim=-1)
    aux_hp = torch.sigmoid(ahp_l.float()) if (need_hp or ahp_l is not None) else torch.zeros_like(v_win)

    if is_combat_end is not None:
        ce_gpu = is_combat_end[:n].to(device, non_blocking=True).ne(0)
        if ce_gpu.any():
            v_combat = torch.where(ce_gpu, v_win, v_combat)
            if leaf_hp_frac is not None:
                aux_hp = torch.where(ce_gpu, leaf_hp_frac[:n].to(device, non_blocking=True), aux_hp)
    return logits_f, v_win, v_mile, v_combat, aux_hp


def distill_ppo_loss(
    logits: torch.Tensor,
    vw_l: torch.Tensor,
    vm_l: torch.Tensor,
    vc_l: torch.Tensor,
    hp_l: torch.Tensor,
    actions: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    ret_w: torch.Tensor,
    ret_m: torch.Tensor,
    ret_c: torch.Tensor,
    hp_t: torch.Tensor,
    hp_m: torch.Tensor,
    is_macro_f: torch.Tensor,
    is_expert_f: torch.Tensor,
    pi_expert: torch.Tensor,
    v_expert: torch.Tensor,
    has_v_expert_f: torch.Tensor,
    clip_coef: float,
    vf_coef: float,
    aux_hp_coef: float,
    distill_pi_coef: float,
    v_mcts_blend: float,
    ent_c: float,
    ent_m: float,
    inv_accum: float,
    mile_min: float,
    mile_max: float,
    mile_bins: int,
    combat_min: float,
    combat_max: float,
    combat_bins: int,
    v_expert_is_vwin: bool,
    ref_logits: torch.Tensor | None = None,
    v_root: torch.Tensor | None = None,
    kl_anchor_coef: float = 0.0,
    awd_beta: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    new_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

    # 1. Expert Iteration Policy Distillation CE on Lethal & MCTS steps (is_expert == 1)
    #    Safe masked sum: pi_expert is strictly 0 on illegal moves; optional Advantage-Weighted Distillation (AWD)
    ce_per = -(pi_expert.float() * log_probs.clamp(min=-30.0)).sum(dim=-1)
    exp_cnt = is_expert_f.sum().clamp(min=1.0)
    if awd_beta > 0.0 and v_root is not None:
        raw_awd = torch.where(
            has_v_expert_f > 0.5,
            (1.0 + awd_beta * (v_expert - v_root)).clamp(0.25, 2.5),
            torch.ones_like(v_expert),
        )
        awd_mean = ((raw_awd * is_expert_f).sum() / exp_cnt).clamp(min=1e-4)
        w_awd = raw_awd / awd_mean
        distill_pi_loss = (ce_per * w_awd * is_expert_f).sum() / exp_cnt
    else:
        distill_pi_loss = (ce_per * is_expert_f).sum() / exp_cnt
    # Scale by actual fraction of expert steps in batch so gradient magnitude stays balanced
    exp_frac = is_expert_f.mean()
    weighted_distill_pi = distill_pi_coef * distill_pi_loss * exp_frac.clamp(min=0.05)

    # 2. Clipped PPO Policy Loss on non-expert steps (ALL Macro + confident Combat)
    ppo_mask = 1.0 - is_expert_f
    ppo_cnt = ppo_mask.sum().clamp(min=1.0)
    log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
    ratio = log_ratio.exp()
    pg1 = -adv * ratio
    pg2 = -adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    pg_loss = (torch.maximum(pg1, pg2) * ppo_mask).sum() / ppo_cnt

    # Optional KL-anchor against initial policy on non-expert / Macro steps to prevent Macro forgetting
    kl_anchor_term = logits.new_zeros(())
    if kl_anchor_coef > 0.0 and ref_logits is not None:
        ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
        ref_p = ref_lp.exp()
        kl_elem = torch.where(ref_p > 1e-9, ref_p * (ref_lp - log_probs.clamp(min=-30.0)), torch.zeros_like(ref_p))
        kl_per = kl_elem.sum(dim=-1).clamp(min=0.0)
        anc_w = ppo_mask * (1.0 + is_macro_f)
        kl_anchor_term = kl_anchor_coef * ((kl_per * anc_w).sum() / anc_w.sum().clamp(min=1.0))

    # Gentle entropy bonus on non-expert steps (prevents Macro collapse while letting Combat sharpen)
    ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1)
    is_cbt_f = 1.0 - is_macro_f
    ent_w = (ent_m * is_macro_f + ent_c * is_cbt_f) * ppo_mask
    ent_loss = -(ent * ent_w).sum() / ppo_cnt

    # 3. Value Losses (V_win BCE + V_mile TwoHot + MCTS-masked V_combat TwoHot + aux_hp BCE)
    if v_expert_is_vwin:
        eff_ret_w = torch.where(
            has_v_expert_f > 0.5,
            (1.0 - v_mcts_blend) * ret_w + v_mcts_blend * v_expert.clamp(0.0, 1.0),
            ret_w,
        ).clamp(0.0, 1.0)
        vw_loss = F.binary_cross_entropy_with_logits(vw_l.float(), eff_ret_w)
        cbt_cnt = is_cbt_f.sum().clamp(min=1.0)
        # Keep v_combat_head connected to autograd graph with 0 weight for DDP (find_unused_parameters=False)
        vc_loss = vc_l.float().sum() * 0.0
        vc_term = vc_loss
    else:
        vw_loss = F.binary_cross_entropy_with_logits(vw_l.float(), ret_w.clamp(0.0, 1.0))
        cbt_cnt = is_cbt_f.sum().clamp(min=1.0)
        vexp_cnt = has_v_expert_f.sum()
        tc = encode_twohot(v_expert.clamp(combat_min, combat_max), combat_min, combat_max, combat_bins)
        vc_per = -(tc * F.log_softmax(vc_l.float(), dim=-1)).sum(dim=-1)
        vc_loss = (vc_per * has_v_expert_f).sum() / vexp_cnt.clamp(min=1.0)
        vc_term = (0.5 * v_mcts_blend) * vc_loss * (vexp_cnt > 0.5).float()

    tm = encode_twohot(ret_m, mile_min, mile_max, mile_bins)
    vm_loss = -(tm * F.log_softmax(vm_l.float(), dim=-1)).sum(dim=-1).mean()

    hp_cnt = hp_m.sum().clamp(min=1.0)
    hp_loss = (F.binary_cross_entropy_with_logits(hp_l.float(), hp_t.clamp(0.0, 1.0), reduction="none") * hp_m).sum() / hp_cnt

    total_loss = (
        weighted_distill_pi
        + pg_loss * (1.0 - exp_frac).clamp(min=0.25)
        + ent_loss
        + kl_anchor_term
        + vf_coef * (vw_loss + 0.5 * vm_loss + vc_term)
        + aux_hp_coef * hp_loss
    ) * inv_accum

    with torch.no_grad():
        approx_kl = (((ratio - 1.0) - log_ratio) * ppo_mask).sum() / ppo_cnt
        clipfrac = (((ratio - 1.0).abs() > clip_coef).float() * ppo_mask).sum() / ppo_cnt
        ent_c_mean = (ent * is_cbt_f).sum() / cbt_cnt
        ent_m_mean = (ent * is_macro_f).sum() / is_macro_f.sum().clamp(min=1.0)
        stats = torch.stack([
            pg_loss.detach(),
            distill_pi_loss.detach(),
            vw_loss.detach(),
            vm_loss.detach(),
            vc_loss.detach(),
            hp_loss.detach(),
            approx_kl.detach(),
            clipfrac.detach(),
            ent_c_mean.detach(),
            ent_m_mean.detach(),
            exp_frac.detach(),
        ]).to(torch.float64)
    return total_loss, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Distributed Online Iterative MCTS Self-Distillation for E2E v3.1")
    ap.add_argument("--init-ckpt", type=str, required=True, help="Unbiased Stage-1 checkpoint (.pt)")
    ap.add_argument("--save-dir", type=str, default="logs/e2e_v31_d384_mcts_distill")
    ap.add_argument("--resume", type=str, default="auto")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--character", choices=["ironclad", "silent", "mixed", "fool", "mixed_all", "regent"], default="ironclad")
    ap.add_argument("--seed", type=int, default=2026)

    # Rollout & optimization
    ap.add_argument("--n-envs", type=int, default=48, help="Parallel full-run envs per worker")
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--total-updates", type=int, default=600)
    ap.add_argument("--microbatch-size", type=int, default=512)
    ap.add_argument("--eff-batch", type=int, default=65536)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr-start", type=float, default=2.0e-5)
    ap.add_argument("--lr-end", type=float, default=5.0e-6)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)

    # Distillation & PPO weights
    ap.add_argument("--distill-pi-coef", type=float, default=1.2)
    ap.add_argument("--v-mcts-blend", type=float, default=0.5)
    ap.add_argument("--sharp-alpha", type=float, default=0.5, help="Mix ratio of best_c one-hot vs visit dist in pi_MCTS")
    ap.add_argument("--kl-anchor-coef", type=float, default=0.0, help="KL anchor coef vs init policy on non-expert/macro steps")
    ap.add_argument("--awd-beta", type=float, default=0.0, help="Advantage-Weighted Distillation strength on (v_expert - v_root)")
    ap.add_argument("--clip-coef", type=float, default=0.15)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--aux-hp-coef", type=float, default=0.25)
    ap.add_argument("--ent-coef-combat", type=float, default=0.002)
    ap.add_argument("--ent-coef-macro", type=float, default=0.008)
    ap.add_argument("--priv-dropout", type=float, default=0.50)
    ap.add_argument("--alpha-mile", type=float, default=0.10)

    # Hybrid L4 Teacher Planner configuration (updated to winning ablation arm!)
    ap.add_argument("--leaf-value", type=str, default="v_combat", choices=["v_combat", "v_win"])
    ap.add_argument("--p-thresh", type=float, default=0.80)
    ap.add_argument("--elite-p-thresh", type=float, default=0.90)
    ap.add_argument("--boss-p-cap", type=float, default=0.995)
    ap.add_argument("--n-worlds", type=int, default=8)
    ap.add_argument("--sims-per-world", type=int, default=16)
    ap.add_argument("--fpu-root", type=float, default=0.20)
    ap.add_argument("--fpu-child", type=float, default=0.15)
    ap.add_argument("--select-mode", type=int, default=2)
    ap.add_argument("--select-param", type=float, default=0.005)
    ap.add_argument("--hp-tb-band", type=float, default=0.0)
    ap.add_argument("--hp-tb-margin", type=float, default=0.015)
    ap.add_argument("--hp-tb-min-v", type=float, default=0.60)
    ap.add_argument("--use-lethal", type=int, default=1)
    ap.add_argument("--lethal-max-nodes", type=int, default=384)

    # Eval & checkpointing
    ap.add_argument("--eval-every-updates", type=int, default=15)
    ap.add_argument("--eval-episodes", type=int, default=512)
    ap.add_argument("--eval-envs", type=int, default=16)
    ap.add_argument("--eval-seed", type=int, default=1100001)
    ap.add_argument("--save-every-updates", type=int, default=50)
    ap.add_argument("--wandb", action="store_true", default=False, help="Enable live Weights & Biases logging on rank 0")
    ap.add_argument("--wandb-entity", type=str, default="2038855322-no")
    ap.add_argument("--wandb-project", type=str, default="SlayTheSpire2")
    ap.add_argument("--wandb-run-name", type=str, default="")
    ap.add_argument("--wandb-proxy", type=str, default="http://127.0.0.1:7897")
    ap.add_argument("--wandb-step-offset", type=int, default=0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.n_envs = 8
        args.rollout_steps = 16
        args.total_updates = 2
        args.microbatch_size = 64
        args.eff_batch = 128
        args.n_worlds = 4
        args.sims_per_world = 4
        args.eval_every_updates = 2
        args.eval_episodes = 8
        args.eval_envs = 4
        args.save_every_updates = 2

    rank, world, local_rank, device = init_distributed()
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed + rank * 1009)
    np.random.seed(args.seed + rank * 1009)

    save_dir = Path(args.save_dir)
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    # Load search library + schema
    lib = load_search_v3_lib()
    dims_c = (ctypes.c_int32 * 20)()
    lib.s3_get_schema_dims(dims_c)
    dim_keys = [
        "global_f", "global_tokens", "pooled_slots", "max_active", "seq_len",
        "token_f", "relic_bits", "max_deck_bag", "max_relic_bag", "max_powers",
        "max_enemies", "power_vocab", "max_cands", "cand_f", "entity_vocab",
        "token_type_vocab", "cand_sem_vocab", "priv_global_f", "priv_max_tokens", "priv_tok_f",
    ]
    dims = {k: int(dims_c[i]) for i, k in enumerate(dim_keys)}

    # Load Stage-1 checkpoint (or resume from latest.pt / explicit path; fail loudly if explicit path is missing!)
    resume_from = resolve_resume_path(args.resume, save_dir)
    ckpt_src = resume_from if resume_from is not None else Path(args.init_ckpt)
    init_raw = torch.load(ckpt_src, map_location="cpu", weights_only=False)
    ckpt_char = init_raw.get("character")
    if ckpt_char is None and isinstance(init_raw.get("args"), dict):
        ckpt_char = init_raw["args"].get("character")
    if ckpt_char is not None and str(ckpt_char) != args.character:
        raise ValueError(
            f"Character mismatch: checkpoint {ckpt_src} has character={ckpt_char!r}, "
            f"but --character={args.character!r} was requested."
        )
    if ckpt_char is None and args.character != "ironclad" and rank == 0:
        print(
            f"[WARN] Loaded checkpoint {ckpt_src} has no 'character' tag; proceeding with --character={args.character!r}.",
            flush=True,
        )
    cfg_d = init_raw.get("cfg") or init_raw.get("model_cfg") or {}
    cfg = E2Ev3ModelConfig(**cfg_d)
    assert (cfg.global_f, cfg.relic_bits, cfg.entity_vocab, cfg.cand_sem_vocab) == (
        dims["global_f"], dims["relic_bits"], dims["entity_vocab"], dims["cand_sem_vocab"]
    ), f"Schema mismatch: ckpt vs C++ lib {dims}"

    model = E2Ev3EntityTransformer(cfg).to(device)
    ema_model = E2Ev3EntityTransformer(cfg).to(device)
    if resume_from is not None:
        model.load_state_dict(_strip_prefix(init_raw["model"]), strict=True)
        ema_sd = init_raw.get("ema_model", init_raw["model"])
        ema_model.load_state_dict(_strip_prefix(ema_sd), strict=True)
        start_upd = int(init_raw.get("update", 0))
        global_steps = int(init_raw.get("global_steps", 0))
        best_eval_wr = float(init_raw.get("best_eval_wr", -1.0))
        ema_steps = int(init_raw.get("ema_steps", 500))
    else:
        wkey = "ema_model" if ("ema_model" in init_raw and isinstance(init_raw["ema_model"], dict)) else "model"
        sd0 = _strip_prefix(init_raw[wkey])
        model.load_state_dict(sd0, strict=True)
        ema_model.load_state_dict(sd0, strict=True)
        start_upd = 0
        global_steps = 0
        best_eval_wr = -1.0
        ema_steps = 500
    ema_model.eval()
    ema_fwd_model: nn.Module = (
        torch.compile(ema_model, dynamic=True) if (device.type == "cuda" and not args.smoke_test) else ema_model
    )
    ref_fwd_model: nn.Module | None = None
    if args.kl_anchor_coef > 0.0:
        anchor_raw = init_raw if resume_from is None else torch.load(Path(args.init_ckpt), map_location="cpu", weights_only=False)
        anchor_key = "ema_model" if ("ema_model" in anchor_raw and isinstance(anchor_raw["ema_model"], dict)) else "model"
        ref_model = E2Ev3EntityTransformer(cfg).to(device)
        ref_model.load_state_dict(_strip_prefix(anchor_raw[anchor_key]), strict=True)
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.eval()
        ref_fwd_model = (
            torch.compile(ref_model, dynamic=True) if (device.type == "cuda" and not args.smoke_test) else ref_model
        )

    orig_model = model
    if device.type == "cuda" and not args.smoke_test:
        model = torch.compile(model)
    if world > 1 and device.type == "cuda":
        ddp_model: nn.Module = DDP(
            model,
            device_ids=[local_rank],
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
            bucket_cap_mb=20,
        )
        if amp_dtype == torch.bfloat16:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_comm_hooks
            ddp_model.register_comm_hook(state=None, hook=ddp_comm_hooks.bf16_compress_hook)
    elif world > 1:
        ddp_model = DDP(model)
    else:
        ddp_model = model

    muon_params, adamw_params = split_muon_adamw_params(ddp_model)
    optimizer = HybridMuonAdamW(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr=args.lr_start,
        muon_lr_mult=1.0,
        muon_momentum=0.95,
        muon_nesterov=True,
        muon_ns_steps=5,
        weight_decay=1e-4,
        use_fused_adamw=(device.type == "cuda"),
        compile_ns=(device.type == "cuda" and not args.smoke_test),
    )
    if resume_from is not None and "optimizer" in init_raw:
        optimizer.load_state_dict(init_raw["optimizer"])
        optimizer.move_state_to(device)

    # Create search vec env + buffers
    N = args.n_envs
    T = args.rollout_steps
    M = dims["max_cands"]
    steps_per_update_global = N * T * world
    total_steps = args.total_updates * steps_per_update_global

    vec = lib.s3_vec_create(N, args.seed + rank * 99991 + start_upd * 100003 + 17, args.ascension)
    if args.character != "ironclad":
        lib.s3_vec_set_character(vec, CHARACTER_MODE_MAP[args.character])
    lib.s3_search_configure(
        vec,
        int(args.n_worlds),
        int(args.sims_per_world),
        1.0,                       # c_puct
        float(args.fpu_child),     # fpu_reduction
        float(args.fpu_root),      # fpu_root_reduction
        0.05,                      # q_scale_floor
        1,                         # use_q_norm
        1.25,                      # prior_temp
        0.0,                       # w_mile
        0.0,                       # w_hp
        0.9995,                    # gamma_turn
        int(args.select_mode),
        float(args.select_param),
    )
    lib.s3_search_configure_hybrid(
        vec,
        1,                         # use_tt
        int(args.use_lethal),
        1,                         # use_loop_ff
        0.0,                       # micro_tiebreak
        0,                         # use_turn_beam
        int(args.lethal_max_nodes),
        8,
    )
    lib.s3_search_configure_hp_tiebreak(
        vec, float(args.hp_tb_band), float(args.hp_tb_margin), float(args.hp_tb_min_v)
    )

    eval_env = E2Ev3VectorEnv(
        n_envs=args.eval_envs,
        seed=args.eval_seed + rank * 1009,
        ascension=args.ascension,
        auto_reset=False,
        emit_priv=False,
        character=args.character,
    )

    main_buf = ObsBuffersV3(N, dims, device, with_priv=True)
    leaf_cap = max(1, N * max(1, args.n_worlds))
    leaf_buf = ObsBuffersV3(leaf_cap, dims, device, with_priv=True)

    env_ids_all = torch.arange(N, dtype=torch.int32)
    nleg_t = torch.zeros(N, dtype=torch.uint8)
    act_t = torch.zeros(N, dtype=torch.uint8)
    rk_t = torch.zeros(N, dtype=torch.uint8)
    bs_t = torch.zeros(N, dtype=torch.uint8)
    hp_t = torch.zeros(N, dtype=torch.int16)
    mhp_t = torch.zeros(N, dtype=torch.int16)

    lethal_ids_t = torch.zeros(N, dtype=torch.int32)
    lethal_cands_t = torch.zeros(N, dtype=torch.int32)
    lethal_found_t = torch.zeros(N, dtype=torch.uint8)

    search_ids_t = torch.zeros(N, dtype=torch.int32)
    search_acts_t = torch.zeros(N, dtype=torch.int32)
    search_q_t = torch.zeros(N, dtype=torch.float32)
    search_flip_t = torch.zeros(N, dtype=torch.uint8)
    search_pi_t = torch.zeros((N, M), dtype=torch.float32)

    root_logits_buf = torch.zeros((N, M), dtype=torch.float32)
    root_vals_buf = torch.zeros((N,), dtype=torch.float32)
    leaf_logits_buf = torch.zeros((leaf_cap, M), dtype=torch.float32)
    leaf_vals_buf = torch.zeros((leaf_cap,), dtype=torch.float32)
    leaf_aux_hp_buf = torch.zeros((leaf_cap,), dtype=torch.float32)
    leaf_cend_buf = torch.zeros((leaf_cap,), dtype=torch.uint8)
    leaf_hp_buf = torch.zeros((leaf_cap,), dtype=torch.float32)

    step_acts_t = torch.zeros(N, dtype=torch.int32)
    step_rw = torch.zeros(N, dtype=torch.float32)
    step_rm = torch.zeros(N, dtype=torch.float32)
    step_done = torch.zeros(N, dtype=torch.uint8)
    step_won = torch.zeros(N, dtype=torch.uint8)
    step_cend = torch.zeros(N, dtype=torch.uint8)
    step_cwon = torch.zeros(N, dtype=torch.uint8)
    step_eact = torch.zeros(N, dtype=torch.uint8)
    step_efl = torch.zeros(N, dtype=torch.uint8)
    step_post_hp = torch.zeros(N, dtype=torch.float32)

    i32_p = ctypes.POINTER(ctypes.c_int32)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    p_all = ctypes.cast(env_ids_all.data_ptr(), i32_p)
    p_nleg = ctypes.cast(nleg_t.data_ptr(), u8_p)
    p_act = ctypes.cast(act_t.data_ptr(), u8_p)
    p_rk = ctypes.cast(rk_t.data_ptr(), u8_p)
    p_bs = ctypes.cast(bs_t.data_ptr(), u8_p)
    p_hp = ctypes.cast(hp_t.data_ptr(), i16_p)
    p_mhp = ctypes.cast(mhp_t.data_ptr(), i16_p)
    p_l_ids = ctypes.cast(lethal_ids_t.data_ptr(), i32_p)
    p_l_cands = ctypes.cast(lethal_cands_t.data_ptr(), i32_p)
    p_l_found = ctypes.cast(lethal_found_t.data_ptr(), u8_p)
    p_s_ids = ctypes.cast(search_ids_t.data_ptr(), i32_p)
    p_s_acts = ctypes.cast(search_acts_t.data_ptr(), i32_p)
    p_s_q = ctypes.cast(search_q_t.data_ptr(), f32_p)
    p_s_flip = ctypes.cast(search_flip_t.data_ptr(), u8_p)
    p_s_pi = ctypes.cast(search_pi_t.data_ptr(), f32_p)
    p_r_log = ctypes.cast(root_logits_buf.data_ptr(), f32_p)
    p_r_val = ctypes.cast(root_vals_buf.data_ptr(), f32_p)
    p_lf_log = ctypes.cast(leaf_logits_buf.data_ptr(), f32_p)
    p_lf_val = ctypes.cast(leaf_vals_buf.data_ptr(), f32_p)
    p_lf_hp_pred = ctypes.cast(leaf_aux_hp_buf.data_ptr(), f32_p)
    p_lf_cend = ctypes.cast(leaf_cend_buf.data_ptr(), u8_p)
    p_lf_hp = ctypes.cast(leaf_hp_buf.data_ptr(), f32_p)
    p_st_acts = ctypes.cast(step_acts_t.data_ptr(), i32_p)
    p_st_rw = ctypes.cast(step_rw.data_ptr(), f32_p)
    p_st_rm = ctypes.cast(step_rm.data_ptr(), f32_p)
    p_st_done = ctypes.cast(step_done.data_ptr(), u8_p)
    p_st_won = ctypes.cast(step_won.data_ptr(), u8_p)
    p_st_cend = ctypes.cast(step_cend.data_ptr(), u8_p)
    p_st_cwon = ctypes.cast(step_cwon.data_ptr(), u8_p)
    p_st_eact = ctypes.cast(step_eact.data_ptr(), u8_p)
    p_st_efl = ctypes.cast(step_efl.data_ptr(), u8_p)
    p_st_php = ctypes.cast(step_post_hp.data_ptr(), f32_p)

    # Pre-allocated GPU rollout buffers (small: 48 * 128 = 6,144 rows ~ 60 MB!)
    fd = torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32
    b_g = torch.empty((T, N, dims["global_f"]), dtype=fd, device=device)
    b_rl = torch.empty((T, N, dims["relic_bits"]), dtype=torch.uint8, device=device)
    b_at = torch.empty((T, N, dims["max_active"]), dtype=torch.int32, device=device)
    b_ae = torch.empty((T, N, dims["max_active"]), dtype=torch.int32, device=device)
    b_af = torch.empty((T, N, dims["max_active"], dims["token_f"]), dtype=fd, device=device)
    b_de = torch.empty((T, N, dims["max_deck_bag"]), dtype=torch.int32, device=device)
    b_dc = torch.empty((T, N, dims["max_deck_bag"], 3), dtype=torch.uint8, device=device)
    b_dm = torch.empty((T, N, dims["max_deck_bag"], 2), dtype=torch.uint8, device=device)
    b_re = torch.empty((T, N, dims["max_relic_bag"]), dtype=torch.int32, device=device)
    b_ppi = torch.empty((T, N, dims["max_powers"]), dtype=torch.int16, device=device)
    b_ppa = torch.empty((T, N, dims["max_powers"]), dtype=torch.int16, device=device)
    b_ept = torch.empty((T, N, dims["max_enemies"]), dtype=torch.uint8, device=device)
    b_epi = torch.empty((T, N, dims["max_enemies"], dims["max_powers"]), dtype=torch.int16, device=device)
    b_epa = torch.empty((T, N, dims["max_enemies"], dims["max_powers"]), dtype=torch.int16, device=device)
    b_cm = torch.empty((T, N, M), dtype=torch.uint8, device=device)
    b_cs = torch.empty((T, N, M), dtype=torch.int16, device=device)
    b_cd = torch.empty((T, N, M), dtype=torch.int16, device=device)
    b_csem = torch.empty((T, N, M), dtype=torch.int16, device=device)
    b_cf = torch.empty((T, N, M, dims["cand_f"]), dtype=fd, device=device)
    b_mc = torch.empty((T, N), dtype=torch.uint8, device=device)
    b_pg = torch.empty((T, N, dims["priv_global_f"]), dtype=fd, device=device)
    b_ptt = torch.empty((T, N, dims["priv_max_tokens"]), dtype=torch.int32, device=device)
    b_pte = torch.empty((T, N, dims["priv_max_tokens"]), dtype=torch.int32, device=device)
    b_ptf = torch.empty((T, N, dims["priv_max_tokens"], dims["priv_tok_f"]), dtype=fd, device=device)

    b_act = torch.empty((T, N), dtype=torch.long, device=device)
    b_logp = torch.empty((T, N), dtype=torch.float32, device=device)
    b_is_exp = torch.empty((T, N), dtype=torch.float32, device=device)
    b_pi_exp = torch.empty((T, N, M), dtype=torch.float32, device=device)
    b_v_exp = torch.empty((T, N), dtype=torch.float32, device=device)
    b_v_root = torch.empty((T, N), dtype=torch.float32, device=device)
    b_has_v_exp = torch.empty((T, N), dtype=torch.float32, device=device)
    b_ref_logits = (
        torch.empty((T, N, M), dtype=torch.float16 if amp_dtype is not None else torch.float32, device=device)
        if args.kl_anchor_coef > 0.0
        else None
    )

    # CPU trajectory buffers for exact dual-timescale GAE
    c_rw = torch.zeros((T, N), dtype=torch.float32)
    c_rm = torch.zeros((T, N), dtype=torch.float32)
    c_done = torch.zeros((T, N), dtype=torch.uint8)
    c_cend = torch.zeros((T, N), dtype=torch.uint8)
    c_cwon = torch.zeros((T, N), dtype=torch.uint8)
    c_is_mac = torch.zeros((T, N), dtype=torch.uint8)
    c_was_prac = torch.zeros((T, N), dtype=torch.uint8)
    c_vw = torch.zeros((T, N), dtype=torch.float32)
    c_vm = torch.zeros((T, N), dtype=torch.float32)
    c_vc = torch.zeros((T, N), dtype=torch.float32)
    c_post_hp = torch.zeros((T, N), dtype=torch.float32)

    if rank == 0:
        cfg_out = {
            "version": "e2e_v3_distill",
            "world_size": world,
            "n_params": sum(p.numel() for p in orig_model.parameters()),
            "steps_per_update_global": steps_per_update_global,
            "global_minibatch": args.eff_batch,
            "args": {**vars(args), "total_steps": total_steps, "preset": "v3_d384_distill"},
            "model_cfg": cfg.__dict__,
        }
        (save_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))
        print(
            f"[STS2 E2E v3.1 MCTS Self-Distill] char={args.character} world={world} init={args.init_ckpt} "
            f"rollout={steps_per_update_global:,} eff_batch={args.eff_batch:,} "
            f"L4=(W{args.n_worlds}xK{args.sims_per_world}, sel={args.select_mode}/{args.select_param}, "
            f"hpTB={args.hp_tb_band}/{args.hp_tb_margin}) lr={args.lr_start:.1e}->{args.lr_end:.1e}",
            flush=True,
        )

    metrics_path = save_dir / "metrics.jsonl"
    wb_logger = None
    if rank == 0 and args.wandb:
        from sts2.train.wandb_sync import WandbMetricLogger  # noqa: PLC0415

        wb_name = args.wandb_run_name or save_dir.name
        wb_logger = WandbMetricLogger(
            entity=args.wandb_entity,
            project=args.wandb_project,
            run_name=wb_name,
            run_id=wb_name.replace("_", "-"),
            proxy=args.wandb_proxy,
            step_offset=args.wandb_step_offset,
            config={**vars(args), "model_cfg": cfg.__dict__},
        )
        print(f"[W&B] Live logging enabled: {wb_logger.url}", flush=True)
    ep_wins_win: deque[int] = deque(maxlen=500)
    ep_fl_win: deque[int] = deque(maxlen=500)
    ep_act_win: deque[int] = deque(maxlen=500)
    t_start = time.perf_counter()
    session_start_steps = global_steps
    reset_ctr = 1

    # Initial obs fetch
    lib.s3_vec_get_obs_subset(vec, p_all, N, *main_buf.pub_ptrs, p_nleg, p_act, p_rk, p_bs, p_hp, p_mhp)
    lib.s3_vec_get_priv_subset(vec, p_all, N, *main_buf.priv_ptrs)

    for upd in range(start_upd + 1, args.total_updates + 1):
        frac = min(1.0, max(0.0, (upd - 1) / max(1, args.total_updates - 1)))
        lr_now = args.lr_end + 0.5 * (args.lr_start - args.lr_end) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # ------------------------------------------------------------------
        # 1. Rollout with Online L4 Hybrid Teacher (`ema_model`)
        # ------------------------------------------------------------------
        ema_model.eval()
        t_r0 = time.perf_counter()
        upd_lethal = upd_search = upd_flip = upd_cbt = 0

        for t in range(T):
            # Store current public + privileged obs into GPU buffer
            b_g[t].copy_(main_buf.cpu["globals"][:N], non_blocking=True)
            b_rl[t].copy_(main_buf.cpu["relics"][:N], non_blocking=True)
            b_at[t].copy_(main_buf.cpu["act_types"][:N], non_blocking=True)
            b_ae[t].copy_(main_buf.cpu["act_eids"][:N], non_blocking=True)
            b_af[t].copy_(main_buf.cpu["act_feats"][:N], non_blocking=True)
            b_de[t].copy_(main_buf.cpu["deck_eids"][:N], non_blocking=True)
            b_dc[t].copy_(main_buf.cpu["deck_counts"][:N], non_blocking=True)
            b_dm[t].copy_(main_buf.cpu["deck_meta"][:N], non_blocking=True)
            b_re[t].copy_(main_buf.cpu["relic_eids"][:N], non_blocking=True)
            b_ppi[t].copy_(main_buf.cpu["p_pwr_ids"][:N], non_blocking=True)
            b_ppa[t].copy_(main_buf.cpu["p_pwr_amts"][:N], non_blocking=True)
            b_ept[t].copy_(main_buf.cpu["e_pwr_tok"][:N], non_blocking=True)
            b_epi[t].copy_(main_buf.cpu["e_pwr_ids"][:N], non_blocking=True)
            b_epa[t].copy_(main_buf.cpu["e_pwr_amts"][:N], non_blocking=True)
            b_cm[t].copy_(main_buf.cpu["cand_mask"][:N], non_blocking=True)
            b_cs[t].copy_(main_buf.cpu["cand_src"][:N], non_blocking=True)
            b_cd[t].copy_(main_buf.cpu["cand_dst"][:N], non_blocking=True)
            b_csem[t].copy_(main_buf.cpu["cand_sem"][:N], non_blocking=True)
            b_cf[t].copy_(main_buf.cpu["cand_feats"][:N], non_blocking=True)
            b_mc[t].copy_(main_buf.cpu["is_macro"][:N], non_blocking=True)
            b_pg[t].copy_(main_buf.cpu["priv_globals"][:N], non_blocking=True)
            b_ptt[t].copy_(main_buf.cpu["priv_tok_types"][:N], non_blocking=True)
            b_pte[t].copy_(main_buf.cpu["priv_tok_eids"][:N], non_blocking=True)
            b_ptf[t].copy_(main_buf.cpu["priv_tok_feats"][:N], non_blocking=True)

            # Public Teacher root forward (Strict No-S/L!) + separate privileged critic baseline for GAE
            logits_gpu, vw_gpu, vm_gpu, vc_gpu, _ = teacher_forward_obs(
                ema_fwd_model, main_buf, N, device, amp_dtype, use_priv=False
            )
            _, vw_priv_gpu, vm_priv_gpu, vc_priv_gpu, _ = teacher_forward_obs(
                ema_fwd_model, main_buf, N, device, amp_dtype, use_priv=True
            )
            c_vw[t].copy_(vw_priv_gpu.cpu())
            c_vm[t].copy_(vm_priv_gpu.cpu())
            c_vc[t].copy_(vc_priv_gpu.cpu())
            root_val_all = vw_gpu if args.leaf_value == "v_win" else vc_gpu
            b_v_root[t].copy_(root_val_all)
            if ref_fwd_model is not None and b_ref_logits is not None:
                ref_log_g, _, _, _, _ = teacher_forward_obs(
                    ref_fwd_model, main_buf, N, device, amp_dtype, use_priv=False
                )
                b_ref_logits[t].copy_(ref_log_g.to(b_ref_logits.dtype))

            log_probs_gpu = F.log_softmax(logits_gpu, dim=-1)
            probs_gpu = log_probs_gpu.exp()
            top1_prob_np = probs_gpu.max(dim=-1).values.cpu().numpy()

            # Sample on-policy action for non-expert steps
            sampled_gpu = torch.multinomial(probs_gpu.clamp(min=0.0), 1).squeeze(-1)
            sampled_lp_gpu = log_probs_gpu.gather(1, sampled_gpu.unsqueeze(1)).squeeze(1)

            acts_cpu = sampled_gpu.to(torch.int32).cpu()
            is_exp_cpu = torch.zeros(N, dtype=torch.float32)
            pi_exp_cpu = torch.zeros((N, M), dtype=torch.float32)
            v_exp_cpu = torch.zeros(N, dtype=torch.float32)
            has_v_exp_cpu = torch.zeros(N, dtype=torch.float32)

            is_mac_np = main_buf.cpu["is_macro"][:N].numpy()
            c_is_mac[t].copy_(main_buf.cpu["is_macro"][:N])
            nleg_np = nleg_t.numpy()
            rk_np = rk_t.numpy()
            cmb_nt = (is_mac_np == 0) & (nleg_np > 1)
            upd_cbt += int(cmb_nt.sum())

            # Step A: Exact 1-Turn Heal-Preserving Lethal Solver pre-pass
            lethal_solved = np.zeros(N, dtype=bool)
            if args.use_lethal and cmb_nt.any():
                l_idx = np.flatnonzero(cmb_nt).astype(np.int32)
                n_l = int(l_idx.size)
                lethal_ids_t[:n_l].copy_(torch.from_numpy(l_idx))
                n_found = int(lib.s3_solve_lethal_subset(vec, p_l_ids, n_l, p_l_cands, p_l_found))
                if n_found > 0:
                    f_mask = lethal_found_t[:n_l].numpy() != 0
                    for k_loc in np.flatnonzero(f_mask):
                        ei = int(l_idx[k_loc])
                        lc = int(lethal_cands_t[k_loc].item())
                        lethal_solved[ei] = True
                        acts_cpu[ei] = lc
                        is_exp_cpu[ei] = 1.0
                        pi_exp_cpu[ei, lc] = 1.0
                        upd_lethal += 1

            # Step B: Tiered L4 Batched PIMC-DAG-MCTS on remaining uncertain/boss combat steps
            m0 = (rk_np == 0) & (top1_prob_np < args.p_thresh)
            m1 = (rk_np == 1) & (top1_prob_np < max(args.p_thresh, args.elite_p_thresh))
            m2 = (rk_np == 2) & (top1_prob_np < args.boss_p_cap)
            srch_mask = cmb_nt & (~lethal_solved) & (m0 | m1 | m2)
            if srch_mask.any() and args.n_worlds > 0 and args.sims_per_world > 0:
                s_idx = np.flatnonzero(srch_mask).astype(np.int32)
                n_s = int(s_idx.size)
                upd_search += n_s
                search_ids_t[:n_s].copy_(torch.from_numpy(s_idx))
                s_idx_gpu = torch.from_numpy(s_idx).to(device)
                root_logits_buf[:n_s].copy_(logits_gpu.index_select(0, s_idx_gpu), non_blocking=False)
                root_val_src = vw_gpu if args.leaf_value == "v_win" else vc_gpu
                root_vals_buf[:n_s].copy_(root_val_src.index_select(0, s_idx_gpu), non_blocking=False)

                s_seed = (args.seed * 1000003 + rank * 65537 + upd * 1021 + t * 13) & 0xFFFFFFFFFFFFFFFF
                lib.s3_search_init_roots(vec, p_s_ids, n_s, p_r_log, p_r_val, int(s_seed))

                use_hp_tb = args.hp_tb_band > 0.0
                for _ in range(args.sims_per_world):
                    bc = int(lib.s3_search_select_leaves(
                        vec, 1, *leaf_buf.pub_ptrs, *leaf_buf.priv_ptrs, p_lf_cend, p_lf_hp
                    ))
                    if bc > 0:
                        ll_g, lvw_g, _, lvc_g, lhp_g = teacher_forward_obs(
                            ema_fwd_model, leaf_buf, bc, device, amp_dtype,
                            use_priv=True, is_combat_end=leaf_cend_buf, leaf_hp_frac=leaf_hp_buf,
                            need_hp=use_hp_tb,
                        )
                        leaf_logits_buf[:bc].copy_(ll_g, non_blocking=False)
                        leaf_vals_buf[:bc].copy_(lvw_g if args.leaf_value == "v_win" else lvc_g, non_blocking=False)
                        if use_hp_tb:
                            leaf_aux_hp_buf[:bc].copy_(lhp_g, non_blocking=False)
                            lib.s3_search_expand_and_backprop_hp(vec, bc, p_lf_log, p_lf_val, p_lf_hp_pred)
                        else:
                            lib.s3_search_expand_and_backprop(vec, bc, p_lf_log, p_lf_val)

                lib.s3_search_get_actions_and_policy(
                    vec, p_s_acts, p_s_q, p_s_flip, p_s_pi, float(args.sharp_alpha)
                )
                upd_flip += int(search_flip_t[:n_s].sum().item())
                for k_loc in range(n_s):
                    ei = int(s_idx[k_loc])
                    acts_cpu[ei] = int(search_acts_t[k_loc].item())
                    is_exp_cpu[ei] = 1.0
                    pi_exp_cpu[ei].copy_(search_pi_t[k_loc])
                    v_exp_cpu[ei] = float(search_q_t[k_loc].item())
                    has_v_exp_cpu[ei] = 1.0

            b_act[t].copy_(acts_cpu.long(), non_blocking=True)
            b_logp[t].copy_(sampled_lp_gpu, non_blocking=True)
            b_is_exp[t].copy_(is_exp_cpu, non_blocking=True)
            b_pi_exp[t].copy_(pi_exp_cpu, non_blocking=True)
            b_v_exp[t].copy_(v_exp_cpu, non_blocking=True)
            b_has_v_exp[t].copy_(has_v_exp_cpu, non_blocking=True)

            # Step all N environments (with auto-reset on done!)
            step_acts_t.copy_(acts_cpu)
            rseed = (args.seed * 1000003 + rank * 131071 + reset_ctr * 9973) & 0xFFFFFFFFFFFFFFFF
            reset_ctr += 1
            lib.s3_vec_step_train_batch(
                vec, p_st_acts, N, int(rseed),
                p_st_rw, p_st_rm, p_st_done, p_st_won, p_st_cend, p_st_cwon, p_st_eact, p_st_efl, p_st_php,
            )

            c_rw[t].copy_(step_rw)
            c_rm[t].copy_(step_rm)
            c_done[t].copy_(step_done)
            c_cend[t].copy_(step_cend)
            c_cwon[t].copy_(step_cwon)
            c_post_hp[t].copy_(step_post_hp)

            if step_done.any():
                for ei in torch.nonzero(step_done, as_tuple=False).squeeze(-1).tolist():
                    ep_wins_win.append(int(step_won[ei].item()))
                    ep_fl_win.append(int(step_efl[ei].item()))
                    ep_act_win.append(int(step_eact[ei].item()))

            # Fetch next obs + priv for next rollout step
            lib.s3_vec_get_obs_subset(vec, p_all, N, *main_buf.pub_ptrs, p_nleg, p_act, p_rk, p_bs, p_hp, p_mhp)
            lib.s3_vec_get_priv_subset(vec, p_all, N, *main_buf.priv_ptrs)

        # Final bootstrap values
        _, last_vw_g, last_vm_g, last_vc_g, _ = teacher_forward_obs(ema_fwd_model, main_buf, N, device, amp_dtype, use_priv=True)
        dt_roll = time.perf_counter() - t_r0

        # ------------------------------------------------------------------
        # 2. Exact Dual-Timescale GAE + Post-Combat HP Targets
        # ------------------------------------------------------------------
        gae_out = compute_semimdp_dual_gae(
            is_macro=c_is_mac,
            was_practice=c_was_prac,
            dones=c_done,
            combat_ended=c_cend,
            rew_win=c_rw,
            rew_mile=c_rm,
            rew_combat=torch.zeros_like(c_rw),
            v_win=c_vw,
            v_mile=c_vm,
            v_combat=c_vc,
            boot_v_win=last_vw_g.cpu(),
            boot_v_mile=last_vm_g.cpu(),
            boot_v_combat=last_vc_g.cpu(),
            gamma_macro=1.0,
            lam_macro=0.98,
            lam_combat=0.95,
        )
        hp_tgt_cpu, hp_mask_cpu = compute_combat_end_hp_targets(
            is_macro=c_is_mac,
            dones=c_done,
            combat_ended=c_cend,
            combat_end_hp_frac=c_post_hp,
        )

        B_flat = T * N
        raw_adv = (gae_out["adv_win"] + args.alpha_mile * gae_out["adv_mile"]).view(B_flat)
        full_mask = torch.ones((B_flat,), dtype=torch.bool)
        norm_adv = normalize_masked_global(raw_adv, full_mask, world, device).to(device)
        f_ret_w = gae_out["ret_win"].view(B_flat).to(device)
        f_ret_m = gae_out["ret_mile"].view(B_flat).to(device)
        f_ret_c = gae_out["ret_combat"].view(B_flat).to(device)
        f_hp_t = hp_tgt_cpu.view(B_flat).to(device)
        f_hp_m = hp_mask_cpu.view(B_flat).to(device)

        # Explained variance on V_mile
        v_pred_flat = c_vm.view(B_flat)
        v_ret_flat = gae_out["ret_mile"].view(B_flat)
        var_y = float(v_ret_flat.var().item())
        ev_mile = 1.0 - float((v_ret_flat - v_pred_flat).var().item()) / max(1e-6, var_y)

        # ------------------------------------------------------------------
        # 3. Student Optimization (DDP + BF16 AllReduce + Muon + EMA)
        # ------------------------------------------------------------------
        ddp_model.train()
        t_opt0 = time.perf_counter()

        f_g = b_g.view(B_flat, dims["global_f"])
        f_rl = b_rl.view(B_flat, dims["relic_bits"])
        f_at = b_at.view(B_flat, dims["max_active"])
        f_ae = b_ae.view(B_flat, dims["max_active"])
        f_af = b_af.view(B_flat, dims["max_active"], dims["token_f"])
        f_de = b_de.view(B_flat, dims["max_deck_bag"])
        f_dc = b_dc.view(B_flat, dims["max_deck_bag"], 3)
        f_dm = b_dm.view(B_flat, dims["max_deck_bag"], 2)
        f_re = b_re.view(B_flat, dims["max_relic_bag"])
        f_ppi = b_ppi.view(B_flat, dims["max_powers"])
        f_ppa = b_ppa.view(B_flat, dims["max_powers"])
        f_ept = b_ept.view(B_flat, dims["max_enemies"])
        f_epi = b_epi.view(B_flat, dims["max_enemies"], dims["max_powers"])
        f_epa = b_epa.view(B_flat, dims["max_enemies"], dims["max_powers"])
        f_cm = b_cm.view(B_flat, M)
        f_cs = b_cs.view(B_flat, M)
        f_cd = b_cd.view(B_flat, M)
        f_csem = b_csem.view(B_flat, M)
        f_cf = b_cf.view(B_flat, M, dims["cand_f"])
        f_mc = b_mc.view(B_flat)
        f_pg = b_pg.view(B_flat, dims["priv_global_f"])
        f_ptt = b_ptt.view(B_flat, dims["priv_max_tokens"])
        f_pte = b_pte.view(B_flat, dims["priv_max_tokens"])
        f_ptf = b_ptf.view(B_flat, dims["priv_max_tokens"], dims["priv_tok_f"])
        f_act = b_act.view(B_flat)
        f_lp = b_logp.view(B_flat)
        f_is_exp = b_is_exp.view(B_flat)
        f_pi_exp = b_pi_exp.view(B_flat, M)
        f_v_exp = b_v_exp.view(B_flat)
        f_v_root = b_v_root.view(B_flat)
        f_has_v_exp = b_has_v_exp.view(B_flat)
        f_ref_logits = b_ref_logits.view(B_flat, M) if b_ref_logits is not None else None

        micro_bs = min(args.microbatch_size, B_flat)
        per_rank_batch = max(micro_bs, args.eff_batch // max(1, world))
        eff_grad_accum = max(1, per_rank_batch // micro_bs)
        macro_chunk = micro_bs * eff_grad_accum
        use_nosync = isinstance(ddp_model, DDP) and eff_grad_accum > 1

        acc_stats = torch.zeros((11,), dtype=torch.float64, device=device)
        n_mb = 0
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(B_flat, device=device)
            ep_has_priv = (torch.rand(B_flat, device=device) >= args.priv_dropout).float()
            for chunk_start in range(0, B_flat, macro_chunk):
                optimizer.zero_grad(set_to_none=True)
                chunk_end = min(chunk_start + macro_chunk, B_flat)
                actual_steps = max(1, math.ceil((chunk_end - chunk_start) / micro_bs))
                inv_acc = 1.0 / float(actual_steps)
                for acc_i in range(actual_steps):
                    s0 = chunk_start + acc_i * micro_bs
                    s1 = min(s0 + micro_bs, chunk_end)
                    idx = perm[s0:s1]
                    sync_ctx = ddp_model.no_sync() if (use_nosync and acc_i < actual_steps - 1) else contextlib.nullcontext()
                    with sync_ctx:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype) if (amp_dtype is not None) else contextlib.nullcontext():
                            logits, vw_l, vm_l, vc_l, hp_l = ddp_model(
                                f_g[idx], f_rl[idx], f_at[idx], f_ae[idx], f_af[idx],
                                f_de[idx], f_dc[idx], f_dm[idx], f_re[idx],
                                f_ppi[idx], f_ppa[idx], f_ept[idx], f_epi[idx], f_epa[idx],
                                f_cm[idx], f_cs[idx], f_cd[idx], f_csem[idx], f_cf[idx], f_mc[idx],
                                f_pg[idx], f_ptt[idx], f_pte[idx], f_ptf[idx], ep_has_priv[s0:s1],
                            )
                        loss, st_t = distill_ppo_loss(
                            logits, vw_l, vm_l, vc_l, hp_l,
                            f_act[idx], f_lp[idx], norm_adv[idx],
                            f_ret_w[idx], f_ret_m[idx], f_ret_c[idx], f_hp_t[idx], f_hp_m[idx],
                            f_mc[idx].float(), f_is_exp[idx], f_pi_exp[idx], f_v_exp[idx], f_has_v_exp[idx],
                            args.clip_coef, args.vf_coef, args.aux_hp_coef,
                            args.distill_pi_coef, args.v_mcts_blend,
                            args.ent_coef_combat, args.ent_coef_macro, inv_acc,
                            cfg.mile_min, cfg.mile_max, cfg.mile_bins,
                            cfg.combat_min, cfg.combat_max, cfg.combat_bins,
                            args.leaf_value == "v_win",
                            ref_logits=(f_ref_logits[idx] if f_ref_logits is not None else None),
                            v_root=f_v_root[idx],
                            kl_anchor_coef=args.kl_anchor_coef,
                            awd_beta=args.awd_beta,
                        )
                        loss.backward()
                    with torch.no_grad():
                        acc_stats.add_(st_t)
                        n_mb += 1

                nn.utils.clip_grad_norm_(ddp_model.parameters(), args.max_grad_norm)
                optimizer.step()
                ema_steps += 1
                eff_decay = min(args.ema_decay, float(ema_steps) / float(ema_steps + 10))
                update_ema(ema_model, ddp_model, decay=eff_decay)

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_opt = time.perf_counter() - t_opt0
        global_steps += steps_per_update_global

        if rank == 0:
            elapsed = time.perf_counter() - t_start
            sps = (global_steps - session_start_steps) / max(1e-6, elapsed)
            st = (acc_stats / max(1, n_mb)).cpu().tolist()
            wr_tr = float(np.mean(ep_wins_win)) if ep_wins_win else 0.0
            fl_tr = float(np.mean(ep_fl_win)) if ep_fl_win else 0.0
            ac_tr = float(np.mean(ep_act_win)) if ep_act_win else 0.0
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
            print(
                f"[v3 Distill Upd {upd:4d}/{args.total_updates}] steps={global_steps:,} sps={sps:,.0f} "
                f"(roll={dt_roll:.2f}s opt={dt_opt:.2f}s vram={vram_gb:.1f}G B={args.eff_batch//1024}K) | "
                f"WR={wr_tr*100:.2f}% F={fl_tr:.1f} | distCE={st[1]:.4f} pg={st[0]:.4f} vw={st[2]:.4f} vc={st[4]:.4f} "
                f"kl={st[6]:.4f} entC={st[8]:.3f} entM={st[9]:.3f} exp={st[10]*100:.1f}% "
                f"(leth={upd_lethal} srch={upd_search} flip={upd_flip}) lr={lr_now:.2e}",
                flush=True,
            )
            train_rec = {
                    "type": "train", "character": args.character, "ts": time.time(), "update": upd, "global_steps": global_steps,
                    "sps": round(sps, 1), "dt_roll": round(dt_roll, 3), "dt_opt": round(dt_opt, 3),
                    "peak_vram_gb": round(vram_gb, 2), "eff_global_batch": args.eff_batch, "lr": lr_now,
                    "train_wr": round(wr_tr, 4), "train_floor": round(fl_tr, 3), "train_act": round(ac_tr, 3),
                    "pg_loss": round(st[0], 5), "distill_ce": round(st[1], 5),
                    "vf_bce": round(st[2], 5), "vf_mile_ce": round(st[3], 5), "vf_combat_ce": round(st[4], 5),
                    "aux_hp_bce": round(st[5], 5), "approx_kl": round(st[6], 5), "clipfrac": round(st[7], 5),
                    "ent_combat": round(st[8], 4), "ent_macro": round(st[9], 4), "explained_var": round(ev_mile, 4),
                    "expert_frac": round(st[10], 4),
                }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(train_rec) + "\n")
            if wb_logger is not None:
                wb_logger.log_raw(train_rec)

        # Periodic 0-ply deterministic unseen-seed evaluation (EMA model)
        if upd % args.eval_every_updates == 0 or upd == args.total_updates:
            t_ev0 = time.perf_counter()
            ev_res = run_deterministic_eval_v3(
                model=ema_model,
                mile_support=ema_model.mile_support,
                combat_support=ema_model.combat_support,
                eval_env=eval_env,
                target_episodes_global=args.eval_episodes,
                eval_seed=args.eval_seed,
                rank=rank,
                world=world,
                device=device,
                amp_dtype=amp_dtype,
            )
            dt_ev = time.perf_counter() - t_ev0
            if rank == 0:
                ewr = ev_res["eval_wr"]
                is_best = ewr > best_eval_wr
                if is_best:
                    best_eval_wr = ewr
                print(
                    f"[v3 Distill EVAL 0-ply Upd {upd:4d}] eps={args.eval_episodes} WR={ewr*100:.2f}% "
                    f"(best={best_eval_wr*100:.2f}%) | Act1={ev_res['eval_act1_pass']*100:.1f}% "
                    f"Act2={ev_res['eval_act2_pass']*100:.1f}% floor={ev_res['eval_avg_floor']:.2f} ({dt_ev:.1f}s)",
                    flush=True,
                )
                eval_rec = {
                        "type": "eval", "character": args.character, "ts": time.time(), "update": upd, "global_steps": global_steps,
                        "eval_episodes": args.eval_episodes, "eval_wr": round(ewr, 5),
                        "best_eval_wr": round(best_eval_wr, 5),
                        "eval_act1_pass": round(ev_res["eval_act1_pass"], 5),
                        "eval_act2_pass": round(ev_res["eval_act2_pass"], 5),
                        "eval_act3_pass": round(ewr, 5),
                        "eval_avg_floor": round(ev_res["eval_avg_floor"], 3),
                        "eval_sec": round(dt_ev, 2),
                    }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(eval_rec) + "\n")
                if wb_logger is not None:
                    wb_logger.log_raw(eval_rec)
                if is_best:
                    atomic_torch_save(
                        {
                            "version": "e2e_v3", "character": args.character, "update": upd, "global_steps": global_steps,
                            "best_eval_wr": best_eval_wr, "cfg": cfg.__dict__,
                            "model": _strip_prefix(orig_model.state_dict()),
                            "ema_model": _strip_prefix(ema_model.state_dict()),
                        },
                        save_dir / "best.pt",
                    )

        if rank == 0 and (upd % args.save_every_updates == 0 or upd == args.total_updates):
            payload = {
                "version": "e2e_v3", "character": args.character, "update": upd, "global_steps": global_steps,
                "best_eval_wr": best_eval_wr, "ema_steps": ema_steps, "cfg": cfg.__dict__,
                "model": _strip_prefix(orig_model.state_dict()),
                "ema_model": _strip_prefix(ema_model.state_dict()),
                "optimizer": optimizer.state_dict(),
            }
            atomic_torch_save(payload, save_dir / "latest.pt")
            if upd % 100 == 0 or upd == args.total_updates:
                atomic_torch_save(payload, save_dir / f"ckpt_upd{upd:06d}.pt")

    if wb_logger is not None:
        wb_logger.finish()
    lib.s3_vec_destroy(vec)
    eval_env.close()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
