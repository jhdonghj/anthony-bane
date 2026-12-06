#!/usr/bin/env python3
"""
Same-Seed GRPO (Group Relative Policy Optimization) for Full-Run STS2 E2E v3.1.

Resets G parallel clones to the exact same run seed (same Neow blessing, map,
encounters, card offers, shops, and RNG stream), rolls each clone to full-run
completion under exploration temperature, and computes zero-seed-variance
group-relative outcome advantages so 100% of policy gradient targets pivotal
macro/combat decisions that actually flip wins/losses.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from sts2.env.vec_env import CHARACTER_MODE_MAP, E2Ev3VectorEnv
from sts2.eval.deterministic import run_deterministic_eval_v3
from sts2.model.layers import update_ema
from sts2.model.transformer import E2Ev3EntityTransformer, E2Ev3ModelConfig
from sts2.train.dist_utils import (
    atomic_torch_save,
    init_distributed,
    resolve_resume_path,
    strip_state_dict_prefix,
)
from sts2.train.muon import HybridMuonAdamW, split_muon_adamw_params

OBS_KEYS: tuple[str, ...] = (
    "globals", "relics", "act_types", "act_eids", "act_feats",
    "deck_eids", "deck_counts", "deck_meta", "relic_eids",
    "p_pwr_ids", "p_pwr_amts", "e_pwr_tok", "e_pwr_ids", "e_pwr_amts",
    "cand_mask", "cand_src", "cand_dst", "cand_sem", "cand_feats", "is_macro",
)


def _eval_multiseed_grpo(
    model: nn.Module,
    mile_support: torch.Tensor,
    combat_support: torch.Tensor,
    eval_env: E2Ev3VectorEnv,
    eval_seeds: list[int],
    episodes_per_seed: int,
    rank: int,
    world: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    per_wr: list[float] = []
    act1s: list[float] = []
    act2s: list[float] = []
    floors: list[float] = []
    secs: list[float] = []
    for sd in eval_seeds:
        ev = run_deterministic_eval_v3(
            model=model,
            mile_support=mile_support,
            combat_support=combat_support,
            eval_env=eval_env,
            target_episodes_global=episodes_per_seed,
            eval_seed=sd,
            rank=rank,
            world=world,
            device=device,
            amp_dtype=amp_dtype,
        )
        per_wr.append(float(ev["eval_wr"]))
        act1s.append(float(ev["eval_act1_pass"]))
        act2s.append(float(ev["eval_act2_pass"]))
        floors.append(float(ev["eval_avg_floor"]))
        secs.append(float(ev["eval_sec"]))
    n = max(1, len(eval_seeds))
    return {
        "eval_episodes": int(episodes_per_seed * n),
        "eval_wr": sum(per_wr) / n,
        "eval_act1_pass": sum(act1s) / n,
        "eval_act2_pass": sum(act2s) / n,
        "eval_act3_pass": sum(per_wr) / n,
        "eval_avg_floor": sum(floors) / n,
        "eval_sec": sum(secs),
        "eval_per_seed_wr": per_wr,
    }


def _grpo_loss(
    logits: torch.Tensor,
    vw_l: torch.Tensor,
    vm_l: torch.Tensor,
    vc_l: torch.Tensor,
    hp_l: torch.Tensor,
    actions: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    ep_won: torch.Tensor,
    is_macro_f: torch.Tensor,
    ref_logits: torch.Tensor,
    clip_coef: float,
    kl_beta: float,
    vf_coef: float,
    ent_c: float,
    ent_m: float,
    macro_adv_mult: float,
    inv_accum: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    new_logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)

    step_w = torch.where(is_macro_f > 0.5, macro_adv_mult, 1.0)
    eff_adv = adv * step_w

    log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
    ratio = log_ratio.exp()
    pg1 = -eff_adv * ratio
    pg2 = -eff_adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    pg_loss = torch.maximum(pg1, pg2).mean()

    ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
    ref_p = ref_lp.exp()
    kl_elem = torch.where(ref_p > 1e-9, ref_p * (ref_lp - log_probs.clamp(min=-30.0)), torch.zeros_like(ref_p))
    kl_ref = kl_elem.sum(dim=-1).clamp(min=0.0).mean()

    vw_loss = F.binary_cross_entropy_with_logits(vw_l.float(), ep_won.clamp(0.0, 1.0))
    # Keep unused heads attached with 0 weight for DDP safety
    dummy_v = (vm_l.float().sum() + vc_l.float().sum() + hp_l.float().sum()) * 0.0

    ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1)
    ent_w = ent_m * is_macro_f + ent_c * (1.0 - is_macro_f)
    ent_loss = -(ent * ent_w).mean()

    loss = (pg_loss + kl_beta * kl_ref + vf_coef * vw_loss + ent_loss + dummy_v) * inv_accum

    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()
        cbt_f = 1.0 - is_macro_f
        ent_c_mean = (ent * cbt_f).sum() / cbt_f.sum().clamp(min=1.0)
        ent_m_mean = (ent * is_macro_f).sum() / is_macro_f.sum().clamp(min=1.0)
        stats = torch.stack([
            pg_loss.detach(),
            kl_ref.detach(),
            vw_loss.detach(),
            approx_kl.detach(),
            clipfrac.detach(),
            ent_c_mean.detach(),
            ent_m_mean.detach(),
        ]).to(torch.float64)
    return loss, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Same-Seed GRPO Trainer for STS2 v0.114.0 E2E v3.1")
    ap.add_argument("--init-ckpt", type=str, required=True, help="Stage 1/2 STSN v25 checkpoint (.pt)")
    ap.add_argument("--save-dir", type=str, default="logs/e2e_v31_regent_grpo")
    ap.add_argument("--resume", type=str, default="auto")
    ap.add_argument("--character", choices=sorted(CHARACTER_MODE_MAP), default="regent")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--seed", type=int, default=3026)

    # Same-seed group layout
    ap.add_argument("--num-groups", type=int, default=16, help="Distinct seeds per update (per rank)")
    ap.add_argument("--group-size", type=int, default=8, help="Parallel identical-seed clones per seed")
    ap.add_argument("--max-ep-steps", type=int, default=1600)
    ap.add_argument("--macro-temp", type=float, default=0.90)
    ap.add_argument("--combat-temp", type=float, default=0.50)

    # GRPO score & optimization
    ap.add_argument("--total-updates", type=int, default=300)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--eff-batch", type=int, default=65536)
    ap.add_argument("--microbatch-size", type=int, default=1024)
    ap.add_argument("--lr-start", type=float, default=1.0e-5)
    ap.add_argument("--lr-end", type=float, default=2.0e-6)
    ap.add_argument("--lr-warmup-updates", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true", default=False)
    ap.add_argument("--clip-coef", type=float, default=0.15)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--vf-coef", type=float, default=0.25)
    ap.add_argument("--ent-coef-combat", type=float, default=0.001)
    ap.add_argument("--ent-coef-macro", type=float, default=0.005)
    ap.add_argument("--macro-adv-mult", type=float, default=1.25)
    ap.add_argument("--floor-coef", type=float, default=0.15)
    ap.add_argument("--hp-coef", type=float, default=0.05)
    ap.add_argument("--hard-seed-prob", type=float, default=0.0, help="Probability of replaying a hard borderline seed")
    ap.add_argument("--hard-seed-cap", type=int, default=256, help="Max rolling capacity of hard-seed bank")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)

    # Eval & checkpointing
    ap.add_argument("--eval-every-updates", type=int, default=15)
    ap.add_argument("--eval-episodes", type=int, default=512)
    ap.add_argument("--eval-envs", type=int, default=64)
    ap.add_argument("--eval-seed", type=int, default=1100001)
    ap.add_argument("--eval-seeds", type=str, default="1100001")
    ap.add_argument("--save-every-updates", type=int, default=25)
    ap.add_argument("--wandb", action="store_true", default=False)
    ap.add_argument("--wandb-entity", type=str, default="2038855322-no")
    ap.add_argument("--wandb-project", type=str, default="SlayTheSpire2")
    ap.add_argument("--wandb-run-name", type=str, default="")
    ap.add_argument("--wandb-proxy", type=str, default="http://127.0.0.1:7897")
    ap.add_argument("--wandb-step-offset", type=int, default=0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        args.num_groups = 2
        args.group_size = 4
        args.max_ep_steps = 128
        args.total_updates = 1
        args.eff_batch = 128
        args.microbatch_size = 64
        args.lr_warmup_updates = 1
        args.eval_every_updates = 1
        args.eval_episodes = 8
        args.eval_envs = 4
        args.eval_seeds = "1100001"
        args.save_every_updates = 1
        args.no_compile = True

    eval_seeds = [int(x.strip()) for x in args.eval_seeds.split(",") if x.strip()] or [int(args.eval_seed)]

    rank, world, _, device = init_distributed()
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed + rank * 1009)
    np.random.seed(args.seed + rank * 1009)

    save_dir = Path(args.save_dir)
    if rank == 0:
        save_dir.mkdir(parents=True, exist_ok=True)

    resume_from = resolve_resume_path(args.resume, save_dir)
    init_raw = torch.load(Path(args.init_ckpt), map_location="cpu", weights_only=False)
    ckpt_src_raw = torch.load(resume_from, map_location="cpu", weights_only=False) if resume_from else init_raw

    cfg_d = ckpt_src_raw.get("cfg") or ckpt_src_raw.get("model_cfg") or {}
    cfg = E2Ev3ModelConfig(**cfg_d)

    model = E2Ev3EntityTransformer(cfg).to(device)
    ema_model = E2Ev3EntityTransformer(cfg).to(device)
    ref_model = E2Ev3EntityTransformer(cfg).to(device)

    init_wkey = "ema_model" if isinstance(init_raw.get("ema_model"), dict) else "model"
    ref_sd = strip_state_dict_prefix(init_raw[init_wkey])
    ref_model.load_state_dict(ref_sd, strict=True)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()

    if resume_from is not None:
        model.load_state_dict(strip_state_dict_prefix(ckpt_src_raw["model"]), strict=True)
        ema_sd = ckpt_src_raw.get("ema_model", ckpt_src_raw["model"])
        ema_model.load_state_dict(strip_state_dict_prefix(ema_sd), strict=True)
        start_upd = int(ckpt_src_raw.get("update", 0))
        global_steps = int(ckpt_src_raw.get("global_steps", 0))
        best_eval_wr = float(ckpt_src_raw.get("best_eval_wr", -1.0))
        ema_steps = int(ckpt_src_raw.get("ema_steps", 500))
    else:
        model.load_state_dict(ref_sd, strict=True)
        ema_model.load_state_dict(ref_sd, strict=True)
        start_upd = 0
        global_steps = 0
        best_eval_wr = -1.0
        ema_steps = 500
    ema_model.eval()
    orig_model = model
    use_compile = device.type == "cuda" and not args.no_compile and not args.smoke_test
    train_model: nn.Module = torch.compile(model, dynamic=True) if use_compile else model
    ref_fwd: nn.Module = torch.compile(ref_model, dynamic=True) if use_compile else ref_model
    ema_fwd: nn.Module = torch.compile(ema_model, dynamic=True) if use_compile else ema_model

    muon_params, adamw_params = split_muon_adamw_params(orig_model)
    optimizer = HybridMuonAdamW(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr=args.lr_start,
        weight_decay=0.01,
        use_fused_adamw=(device.type == "cuda"),
        compile_ns=use_compile,
    )
    if resume_from is not None and "optimizer" in ckpt_src_raw:
        optimizer.load_state_dict(ckpt_src_raw["optimizer"])
        optimizer.move_state_to(device)

    # Create G independent vector envs of size K so clone g at index k shares exact seed k
    K, G = args.num_groups, args.group_size
    envs = []
    for _ in range(G):
        e = E2Ev3VectorEnv(
            n_envs=K,
            ascension=args.ascension,
            emit_priv=False,
            seed=args.seed,
            character=args.character,
        )
        e.set_curriculum(warmup_inject_prob=0.0, combat_practice_prob=0.0, ascension=args.ascension)
        envs.append(e)
    eval_env = E2Ev3VectorEnv(
        n_envs=args.eval_envs,
        ascension=args.ascension,
        emit_priv=False,
        seed=eval_seeds[0],
        character=args.character,
    )
    eval_env.set_curriculum(warmup_inject_prob=0.0, combat_practice_prob=0.0, ascension=args.ascension)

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
    metrics_path = save_dir / "metrics.jsonl"

    if rank == 0:
        print(
            f"[STS2 E2E v3.1 Same-Seed GRPO] char={args.character} groups={K}x{G} "
            f"temps=(M={args.macro_temp:.2f},C={args.combat_temp:.2f}) eff_batch={args.eff_batch:,} "
            f"kl_beta={args.kl_beta} compile={int(use_compile)} "
            f"lr={args.lr_start:.1e}->{args.lr_end:.1e} (warmup={args.lr_warmup_updates}) "
            f"eval_seeds={eval_seeds}",
            flush=True,
        )

    if start_upd == 0:
        ev0 = _eval_multiseed_grpo(
            model=ema_fwd,
            mile_support=ema_model.mile_support,
            combat_support=ema_model.combat_support,
            eval_env=eval_env,
            eval_seeds=eval_seeds,
            episodes_per_seed=args.eval_episodes,
            rank=rank,
            world=world,
            device=device,
            amp_dtype=amp_dtype,
        )
        best_eval_wr = float(ev0["eval_wr"])
        if rank == 0:
            seeds_str = [round(x * 100, 2) for x in ev0["eval_per_seed_wr"]]
            print(
                f"[v3 GRPO EVAL 0-ply Upd    0] eps={ev0['eval_episodes']} WR={best_eval_wr*100:.2f}% "
                f"seeds={seeds_str} | Act1={ev0['eval_act1_pass']*100:.1f}% "
                f"Act2={ev0['eval_act2_pass']*100:.1f}% floor={ev0['eval_avg_floor']:.2f}",
                flush=True,
            )
            if wb_logger is not None:
                wb_logger.log_raw({k: v for k, v in ev0.items() if k != "eval_per_seed_wr"} | {"type": "eval", "update": 0, "global_steps": global_steps, "best_eval_wr": best_eval_wr})

    ep_wins_win: deque[float] = deque(maxlen=500)
    ep_fl_win: deque[float] = deque(maxlen=500)
    hard_seed_bank: deque[int] = deque(maxlen=max(1, args.hard_seed_cap))
    t_start = time.perf_counter()
    session_start_steps = global_steps

    for upd in range(start_upd + 1, args.total_updates + 1):
        frac = min(1.0, max(0.0, (upd - 1) / max(1, args.total_updates - 1)))
        lr_now = args.lr_end + 0.5 * (args.lr_start - args.lr_end) * (1.0 + math.cos(math.pi * frac))
        if args.lr_warmup_updates > 0 and upd <= args.lr_warmup_updates:
            lr_now = args.lr_start * (0.1 + 0.9 * (upd / float(args.lr_warmup_updates)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # 1. Reset all G vector envs to the exact same base_seed (with optional hard-seed replay)
        replayed_hard = False
        if args.hard_seed_prob > 0.0 and len(hard_seed_bank) > 0 and float(np.random.random()) < args.hard_seed_prob:
            base_seed = hard_seed_bank.popleft()
            replayed_hard = True
        else:
            base_seed = args.seed * 1_000_003 + rank * 65_537 + upd * 10_007
        for env in envs:
            env.reset_all(base_seed)

        active = np.ones((G, K), dtype=bool)
        ep_won = np.zeros((G, K), dtype=np.float32)
        ep_floor = np.zeros((G, K), dtype=np.float32)
        ep_hp_frac = np.zeros((G, K), dtype=np.float32)

        traj_obs: dict[str, list[torch.Tensor]] = {k: [] for k in OBS_KEYS}
        traj_act: list[torch.Tensor] = []
        traj_lp: list[torch.Tensor] = []
        traj_ref_log: list[torch.Tensor] = []
        traj_gk: list[np.ndarray] = []

        train_model.eval()
        t_r0 = time.perf_counter()
        for _ in range(args.max_ep_steps):
            if not active.any():
                break
            flat_active = active.reshape(-1)
            act_idx_np = np.flatnonzero(flat_active)
            n_act = int(act_idx_np.size)

            # Gather active obs across G envs
            batch_cpu = {
                k: torch.cat([getattr(env, k) for env in envs], dim=0)[act_idx_np]
                for k in OBS_KEYS
            }
            batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch_cpu.items()}

            with torch.no_grad():
                ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
                with ctx:
                    logits_g, _, _, _, _ = train_model(
                        batch_gpu["globals"], batch_gpu["relics"],
                        batch_gpu["act_types"], batch_gpu["act_eids"], batch_gpu["act_feats"],
                        batch_gpu["deck_eids"], batch_gpu["deck_counts"], batch_gpu["deck_meta"], batch_gpu["relic_eids"],
                        batch_gpu["p_pwr_ids"], batch_gpu["p_pwr_amts"],
                        batch_gpu["e_pwr_tok"], batch_gpu["e_pwr_ids"], batch_gpu["e_pwr_amts"],
                        batch_gpu["cand_mask"], batch_gpu["cand_src"], batch_gpu["cand_dst"], batch_gpu["cand_sem"], batch_gpu["cand_feats"],
                        batch_gpu["is_macro"],
                    )
                    ref_logits_g, _, _, _, _ = ref_fwd(
                        batch_gpu["globals"], batch_gpu["relics"],
                        batch_gpu["act_types"], batch_gpu["act_eids"], batch_gpu["act_feats"],
                        batch_gpu["deck_eids"], batch_gpu["deck_counts"], batch_gpu["deck_meta"], batch_gpu["relic_eids"],
                        batch_gpu["p_pwr_ids"], batch_gpu["p_pwr_amts"],
                        batch_gpu["e_pwr_tok"], batch_gpu["e_pwr_ids"], batch_gpu["e_pwr_amts"],
                        batch_gpu["cand_mask"], batch_gpu["cand_src"], batch_gpu["cand_dst"], batch_gpu["cand_sem"], batch_gpu["cand_feats"],
                        batch_gpu["is_macro"],
                    )

                logits_f = logits_g.float()
                temp = torch.where(
                    batch_gpu["is_macro"].bool(),
                    logits_f.new_full((n_act,), args.macro_temp),
                    logits_f.new_full((n_act,), args.combat_temp),
                ).unsqueeze(-1)
                sample_probs = F.softmax(logits_f / temp.clamp(min=0.05), dim=-1)
                sampled = torch.multinomial(sample_probs.clamp(min=0.0), 1).squeeze(-1)
                old_lp = F.log_softmax(logits_f, dim=-1).gather(1, sampled.unsqueeze(1)).squeeze(1)

            # Filter non-trivial decisions (n_legal > 1) for policy training buffer
            n_legal = batch_cpu["cand_mask"].sum(dim=-1)
            nt_mask = (n_legal > 1).numpy()
            if nt_mask.any():
                nt_idx = torch.from_numpy(np.flatnonzero(nt_mask))
                for ok in OBS_KEYS:
                    traj_obs[ok].append(batch_cpu[ok][nt_idx].clone())
                traj_act.append(sampled.cpu()[nt_idx])
                traj_lp.append(old_lp.cpu()[nt_idx])
                traj_ref_log.append(ref_logits_g.to(torch.float16).cpu()[nt_idx])
                traj_gk.append(act_idx_np[nt_mask])

            # Dispatch actions back to the G vector envs (inactive slots take 0 harmlessly)
            full_actions = np.zeros((G, K), dtype=np.int32)
            full_actions.reshape(-1)[act_idx_np] = sampled.cpu().numpy().astype(np.int32)
            for g in range(G):
                if not active[g].any():
                    continue
                _, info = envs[g].step(full_actions[g])
                dones_np = info["dones"].numpy() == 1
                newly = active[g] & dones_np
                if newly.any():
                    for k in np.flatnonzero(newly):
                        active[g, k] = False
                        w = float(info["wons"][k].item())
                        fl = float(info["ep_floor"][k].item())
                        # globals[:, 0] holds current hp / max_hp or ep_hp; fallback to win/loss ratio if needed
                        hp_f = max(0.0, min(1.0, float(info["ep_hp"][k].item()) / 80.0))
                        ep_won[g, k] = w
                        ep_floor[g, k] = fl
                        ep_hp_frac[g, k] = hp_f
                        ep_wins_win.append(w)
                        ep_fl_win.append(fl)

        dt_roll = time.perf_counter() - t_r0
        batch_wr = float(ep_won.mean())
        if replayed_hard:
            if 0.0 < batch_wr < 0.75:
                hard_seed_bank.append(base_seed)
        elif 0.0 < batch_wr <= 0.65:
            hard_seed_bank.append(base_seed)
        finished_mask = ~active  # in smoke_test with short max_ep_steps some runs stay unfinished
        if not finished_mask.any():
            # Fallback to current progress in very short smoke runs
            scores = ep_won + args.floor_coef * (ep_floor / 50.0) + args.hp_coef * ep_hp_frac
        else:
            scores = ep_won + args.floor_coef * (ep_floor / 50.0) + args.hp_coef * ep_hp_frac

        # 2. Compute zero-seed-variance group-relative advantages within each seed group k
        adv_gk = np.zeros((G, K), dtype=np.float32)
        pivotal_groups = 0
        for k in range(K):
            grp = scores[:, k]
            sd = float(np.std(grp))
            if sd >= 1e-3:
                pivotal_groups += 1
                mu = float(np.mean(grp))
                adv_gk[:, k] = np.clip((grp - mu) / (sd + 1e-4), -3.0, 3.0)

        t_opt0 = time.perf_counter()
        stats_sum = torch.zeros((7,), dtype=torch.float64, device=device)
        n_mb = 0
        n_steps_buf = 0

        if traj_act:
            gk_all = np.concatenate(traj_gk, axis=0)
            step_adv_np = adv_gk.reshape(-1)[gk_all]
            # Keep only steps from pivotal seed groups (adv != 0) when available
            keep_mask = np.abs(step_adv_np) > 1e-6
            if not keep_mask.any():
                keep_mask = np.ones_like(step_adv_np, dtype=bool)
            keep_idx = torch.from_numpy(np.flatnonzero(keep_mask))
            n_steps_buf = int(keep_idx.numel())

            cat_obs = {ok: torch.cat(traj_obs[ok], dim=0)[keep_idx] for ok in OBS_KEYS}
            cat_act = torch.cat(traj_act, dim=0)[keep_idx]
            cat_lp = torch.cat(traj_lp, dim=0)[keep_idx]
            cat_ref = torch.cat(traj_ref_log, dim=0)[keep_idx]
            cat_adv = torch.from_numpy(step_adv_np[keep_mask]).float()
            cat_won = torch.from_numpy(ep_won.reshape(-1)[gk_all[keep_mask]]).float()

            train_model.train()
            mb = min(args.microbatch_size, n_steps_buf)
            macro_chunk = max(mb, args.eff_batch)

            for _ in range(args.ppo_epochs):
                perm = torch.randperm(n_steps_buf)
                for chunk_start in range(0, n_steps_buf, macro_chunk):
                    chunk_end = min(chunk_start + macro_chunk, n_steps_buf)
                    actual_steps = max(1, math.ceil((chunk_end - chunk_start) / mb))
                    inv_acc = 1.0 / float(actual_steps)
                    optimizer.zero_grad(set_to_none=True)
                    for acc_i in range(actual_steps):
                        s0 = chunk_start + acc_i * mb
                        s1 = min(s0 + mb, chunk_end)
                        idx = perm[s0:s1]
                        g_b = {ok: cat_obs[ok][idx].to(device, non_blocking=True) for ok in OBS_KEYS}
                        ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype else contextlib.nullcontext()
                        with ctx:
                            logits, vw_l, vm_l, vc_l, hp_l = train_model(
                                g_b["globals"], g_b["relics"],
                                g_b["act_types"], g_b["act_eids"], g_b["act_feats"],
                                g_b["deck_eids"], g_b["deck_counts"], g_b["deck_meta"], g_b["relic_eids"],
                                g_b["p_pwr_ids"], g_b["p_pwr_amts"],
                                g_b["e_pwr_tok"], g_b["e_pwr_ids"], g_b["e_pwr_amts"],
                                g_b["cand_mask"], g_b["cand_src"], g_b["cand_dst"], g_b["cand_sem"], g_b["cand_feats"],
                                g_b["is_macro"],
                            )
                        loss, st_t = _grpo_loss(
                            logits, vw_l, vm_l, vc_l, hp_l,
                            cat_act[idx].to(device), cat_lp[idx].to(device),
                            cat_adv[idx].to(device), cat_won[idx].to(device),
                            g_b["is_macro"].float(), cat_ref[idx].to(device),
                            args.clip_coef, args.kl_beta, args.vf_coef,
                            args.ent_coef_combat, args.ent_coef_macro, args.macro_adv_mult, inv_acc,
                        )
                        loss.backward()
                        with torch.no_grad():
                            stats_sum.add_(st_t)
                            n_mb += 1
                    nn.utils.clip_grad_norm_(orig_model.parameters(), args.max_grad_norm)
                    optimizer.step()
                    ema_steps += 1
                    eff_decay = min(args.ema_decay, float(ema_steps) / float(ema_steps + 10))
                    update_ema(ema_model, orig_model, decay=eff_decay)
            del traj_obs, cat_obs

        dt_opt = time.perf_counter() - t_opt0
        global_steps += sum(len(x) for x in traj_act) if traj_act else 0

        if rank == 0:
            elapsed = time.perf_counter() - t_start
            sps = (global_steps - session_start_steps) / max(1e-6, elapsed)
            st = (stats_sum / max(1, n_mb)).cpu().tolist()
            wr_tr = float(np.mean(ep_wins_win)) if ep_wins_win else float(ep_won.mean())
            fl_tr = float(np.mean(ep_fl_win)) if ep_fl_win else float(ep_floor.mean())
            print(
                f"[v3 GRPO Upd {upd:4d}/{args.total_updates}] steps={global_steps:,} sps={sps:,.0f} "
                f"(roll={dt_roll:.2f}s opt={dt_opt:.2f}s piv={pivotal_groups}/{K} keep={n_steps_buf}) | "
                f"WR={wr_tr*100:.2f}% F={fl_tr:.1f} | pg={st[0]:.4f} klRef={st[1]:.4f} vw={st[2]:.4f} "
                f"kl={st[3]:.4f} entC={st[5]:.3f} entM={st[6]:.3f} lr={lr_now:.2e}",
                flush=True,
            )
            train_rec = {
                "type": "train", "character": args.character, "ts": time.time(),
                "update": upd, "global_steps": global_steps, "lr": lr_now,
                "pivotal_groups": pivotal_groups, "keep_steps": n_steps_buf, "train_wr": round(wr_tr, 4),
                "pg_loss": round(st[0], 5), "kl_ref": round(st[1], 5), "vf_bce": round(st[2], 5),
                "approx_kl": round(st[3], 5), "ent_combat": round(st[5], 4), "ent_macro": round(st[6], 4),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(train_rec) + "\n")
            if wb_logger is not None:
                wb_logger.log_raw(train_rec)

        if upd % args.eval_every_updates == 0 or upd == args.total_updates:
            ev = _eval_multiseed_grpo(
                model=ema_fwd,
                mile_support=ema_model.mile_support,
                combat_support=ema_model.combat_support,
                eval_env=eval_env,
                eval_seeds=eval_seeds,
                episodes_per_seed=args.eval_episodes,
                rank=rank,
                world=world,
                device=device,
                amp_dtype=amp_dtype,
            )
            ewr = ev["eval_wr"]
            is_best = ewr > best_eval_wr
            if is_best:
                best_eval_wr = ewr
            if rank == 0:
                seeds_str = [round(x * 100, 2) for x in ev["eval_per_seed_wr"]]
                print(
                    f"[v3 GRPO EVAL 0-ply Upd {upd:4d}] eps={ev['eval_episodes']} WR={ewr*100:.2f}% "
                    f"(best={best_eval_wr*100:.2f}%) seeds={seeds_str} | Act1={ev['eval_act1_pass']*100:.1f}% "
                    f"Act2={ev['eval_act2_pass']*100:.1f}% floor={ev['eval_avg_floor']:.2f}",
                    flush=True,
                )
                if wb_logger is not None:
                    wb_logger.log_raw({k: v for k, v in ev.items() if k != "eval_per_seed_wr"} | {"type": "eval", "update": upd, "global_steps": global_steps, "best_eval_wr": best_eval_wr})
                if is_best:
                    atomic_torch_save(
                        {
                            "version": "e2e_v3", "character": args.character, "update": upd,
                            "global_steps": global_steps, "best_eval_wr": best_eval_wr, "cfg": cfg.__dict__,
                            "model": strip_state_dict_prefix(orig_model.state_dict()),
                            "ema_model": strip_state_dict_prefix(ema_model.state_dict()),
                        },
                        save_dir / "best.pt",
                    )

        if rank == 0 and (upd % args.save_every_updates == 0 or upd == args.total_updates):
            atomic_torch_save(
                {
                    "version": "e2e_v3", "character": args.character, "update": upd,
                    "global_steps": global_steps, "best_eval_wr": best_eval_wr, "ema_steps": ema_steps,
                    "cfg": cfg.__dict__,
                    "model": strip_state_dict_prefix(orig_model.state_dict()),
                    "ema_model": strip_state_dict_prefix(ema_model.state_dict()),
                    "optimizer": optimizer.state_dict(),
                },
                save_dir / "latest.pt",
            )

    if wb_logger is not None:
        wb_logger.finish()
    for env in envs:
        env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
