"""Deterministic 0-ply full-run evaluation harness (Strict No-S/L: emit_priv=False, has_priv=0)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from sts2.env.vec_env import E2Ev3VectorEnv
from sts2.model.transformer import act_v3_from_tensors


@torch.no_grad()
def run_deterministic_eval_v3(
    model: nn.Module,
    mile_support: torch.Tensor,
    combat_support: torch.Tensor,
    eval_env: E2Ev3VectorEnv,
    target_episodes_global: int,
    eval_seed: int,
    rank: int,
    world: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_steps_per_ep: int = 6000,
) -> dict[str, float]:
    """Unbiased complete-wave distributed deterministic evaluation on clean A10 full runs (Strict No-S/L!)."""
    model.eval()
    per_rank_target = max(1, math.ceil(target_episodes_global / max(1, world)))
    eval_env.set_curriculum(warmup_inject_prob=0.0, combat_practice_prob=0.0, ascension=eval_env.ascension)

    wins = 0
    act1_pass = 0
    act2_pass = 0
    sum_floor = 0.0
    n_done = 0
    wave_idx = 0

    eval_gpu_slab, eval_gpu_views = (
        eval_env.alloc_gpu_obs_slab(device) if device.type == "cuda" else (None, None)
    )

    t0 = time.perf_counter()
    while n_done < per_rank_target:
        wave_size = min(eval_env.n_envs, per_rank_target - n_done)
        eval_env.reset_all(seed=eval_seed + rank * 1_000_003 + wave_idx * 10_007)
        obs = eval_env.obs_dict()
        slot_done = np.zeros(eval_env.n_envs, dtype=bool)
        if wave_size < eval_env.n_envs:
            slot_done[wave_size:] = True

        for _ in range(max_steps_per_ep):
            # Strict No-S/L: priv_* = None, has_priv = None!
            if eval_gpu_slab is not None and eval_gpu_views is not None:
                eval_gpu_slab.copy_(eval_env.obs_slab, non_blocking=True)
                g_obs = eval_gpu_views
                acts, _, _, _, _ = act_v3_from_tensors(
                    model, mile_support, combat_support,
                    g_obs["globals"], g_obs["relics"],
                    g_obs["act_types"], g_obs["act_eids"], g_obs["act_feats"],
                    g_obs["deck_eids"], g_obs["deck_counts"], g_obs["deck_meta"], g_obs["relic_eids"],
                    g_obs["p_pwr_ids"], g_obs["p_pwr_amts"],
                    g_obs["e_pwr_tok"], g_obs["e_pwr_ids"], g_obs["e_pwr_amts"],
                    g_obs["cand_mask"], g_obs["cand_src"], g_obs["cand_dst"], g_obs["cand_sem"], g_obs["cand_feats"],
                    g_obs["is_macro"],
                    pg=None, ptt=None, pte=None, ptf=None, has_priv=None,
                    deterministic=True,
                    amp_dtype=amp_dtype,
                )
                eval_env.actions_buf.copy_(acts, non_blocking=False)
                obs, info = eval_env.step(eval_env.actions_buf)
            else:
                acts, _, _, _, _ = act_v3_from_tensors(
                    model, mile_support, combat_support,
                    obs["globals"], obs["relics"],
                    obs["act_types"], obs["act_eids"], obs["act_feats"],
                    obs["deck_eids"], obs["deck_counts"], obs["deck_meta"], obs["relic_eids"],
                    obs["p_pwr_ids"], obs["p_pwr_amts"],
                    obs["e_pwr_tok"], obs["e_pwr_ids"], obs["e_pwr_amts"],
                    obs["cand_mask"], obs["cand_src"], obs["cand_dst"], obs["cand_sem"], obs["cand_feats"],
                    obs["is_macro"],
                    pg=None, ptt=None, pte=None, ptf=None, has_priv=None,
                    deterministic=True,
                    amp_dtype=amp_dtype,
                )
                obs, info = eval_env.step(acts)
            dones_np = info["dones"].numpy() == 1
            newly_done = dones_np & (~slot_done)
            if newly_done.any():
                for k in np.flatnonzero(newly_done):
                    slot_done[k] = True
                    w = int(info["wons"][k].item())
                    a = int(info["ep_act"][k].item())
                    fl = int(info["ep_floor"][k].item())
                    wins += w
                    if a >= 2:
                        act1_pass += 1
                    if a >= 3:
                        act2_pass += 1
                    sum_floor += float(fl)
                    n_done += 1
                if slot_done.all():
                    break

        if not slot_done.all():
            for k in np.flatnonzero(~slot_done):
                slot_done[k] = True
                a = int(info["ep_act"][k].item())
                fl = int(info["ep_floor"][k].item())
                if a >= 2:
                    act1_pass += 1
                if a >= 3:
                    act2_pass += 1
                sum_floor += float(fl)
                n_done += 1
        wave_idx += 1

    stats = torch.tensor(
        [float(wins), float(act1_pass), float(act2_pass), float(sum_floor), float(n_done)],
        dtype=torch.float64,
        device=device,
    )
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    tot_eps = max(1.0, float(stats[4].item()))
    dt = time.perf_counter() - t0
    return {
        "eval_episodes": int(stats[4].item()),
        "eval_wr": float(stats[0].item() / tot_eps),
        "eval_act1_pass": float(stats[1].item() / tot_eps),
        "eval_act2_pass": float(stats[2].item() / tot_eps),
        "eval_act3_pass": float(stats[0].item() / tot_eps),
        "eval_avg_floor": float(stats[3].item() / tot_eps),
        "eval_sec": float(dt),
    }
