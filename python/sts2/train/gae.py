"""Dual-timescale Semi-MDP GAE, combat-end HP targets, and global masked advantage normalization."""
from __future__ import annotations

import math

import torch
import torch.distributed as dist


def compute_semimdp_dual_gae(
    is_macro: torch.Tensor,         # (T, N) uint8
    was_practice: torch.Tensor,     # (T, N) uint8
    dones: torch.Tensor,            # (T, N) uint8
    combat_ended: torch.Tensor,     # (T, N) uint8
    rew_win: torch.Tensor,          # (T, N) float32
    rew_mile: torch.Tensor,         # (T, N) float32
    rew_combat: torch.Tensor,       # (T, N) float32
    v_win: torch.Tensor,            # (T, N) float32
    v_mile: torch.Tensor,           # (T, N) float32
    v_combat: torch.Tensor,         # (T, N) float32
    boot_v_win: torch.Tensor,       # (N,) float32
    boot_v_mile: torch.Tensor,      # (N,) float32
    boot_v_combat: torch.Tensor,    # (N,) float32
    gamma_macro: float = 1.0,
    lam_macro: float = 0.98,
    lam_combat: float = 0.95,
    mile_min: float = -1.0,
    mile_max: float = 8.0,
    combat_min: float = -2.0,
    combat_max: float = 2.0,
) -> dict[str, torch.Tensor]:
    """
    Vectorized Semi-MDP Dual-Timescale GAE:
      1) Macro clock (gamma_macro=1.0, lam_macro=0.98): runs strictly across full-run Macro steps
         with zero lambda dilution across intervening combat steps!
      2) Combat clock (gamma=1.0, lam_combat=0.95): cuts cleanly at fight boundaries (`combat_ended`),
         bootstrapping full-run combat wins from V_macro(s_post_combat) = (V_win, V_mile).
      3) Combat Practice clock (gamma=1.0, lam_combat=0.95): uses V_combat baseline and cuts only at
         practice episode termination (`dones`), carrying full credit across Pool 3 DoubleBoss!
    """
    T, N = v_win.shape
    adv_win = torch.zeros((T, N), dtype=torch.float32)
    adv_mile = torch.zeros((T, N), dtype=torch.float32)
    adv_prac = torch.zeros((T, N), dtype=torch.float32)
    ret_win = torch.zeros((T, N), dtype=torch.float32)
    ret_mile = torch.zeros((T, N), dtype=torch.float32)
    ret_combat = torch.zeros((T, N), dtype=torch.float32)

    # Macro clock backward accumulators
    next_m_vwin = boot_v_win.clone()
    next_m_vmile = boot_v_mile.clone()
    m_nonterm = torch.ones((N,), dtype=torch.float32)
    gae_m_win = torch.zeros((N,), dtype=torch.float32)
    gae_m_mile = torch.zeros((N,), dtype=torch.float32)
    cum_r_win = torch.zeros((N,), dtype=torch.float32)
    cum_r_mile = torch.zeros((N,), dtype=torch.float32)

    # Full-run combat clock backward accumulators
    gae_c_win = torch.zeros((N,), dtype=torch.float32)
    gae_c_mile = torch.zeros((N,), dtype=torch.float32)

    # Practice combat clock backward accumulator
    gae_p = torch.zeros((N,), dtype=torch.float32)

    for t in reversed(range(T)):
        is_prac = was_practice[t].ne(0)
        is_full = ~is_prac
        is_mac = is_macro[t].ne(0)
        is_full_mac = is_full & is_mac
        is_full_cmb = is_full & (~is_mac)

        done_b = dones[t].ne(0)
        nonterm = (~done_b).float()
        cend_b = combat_ended[t].ne(0)

        next_vw = boot_v_win if t == T - 1 else v_win[t + 1]
        next_vm = boot_v_mile if t == T - 1 else v_mile[t + 1]
        next_vc = boot_v_combat if t == T - 1 else v_combat[t + 1]

        # Reset accumulators whenever episode ended at step t
        if done_b.any():
            keep_full = nonterm
            m_nonterm = m_nonterm * keep_full
            gae_m_win = gae_m_win * keep_full
            gae_m_mile = gae_m_mile * keep_full
            cum_r_win = cum_r_win * keep_full
            cum_r_mile = cum_r_mile * keep_full
            next_m_vwin = next_m_vwin * keep_full
            next_m_vmile = next_m_vmile * keep_full
            gae_c_win = gae_c_win * keep_full
            gae_c_mile = gae_c_mile * keep_full
            gae_p = gae_p * keep_full

        # --- A. Full-run Macro step: advance Macro clock ---
        if is_full_mac.any():
            fm_f = is_full_mac.float()
            d_mw = (rew_win[t] + cum_r_win) + gamma_macro * next_m_vwin * m_nonterm - v_win[t]
            d_mm = (rew_mile[t] + cum_r_mile) + gamma_macro * next_m_vmile * m_nonterm - v_mile[t]
            new_gae_mw = d_mw + gamma_macro * lam_macro * m_nonterm * gae_m_win
            new_gae_mm = d_mm + gamma_macro * lam_macro * m_nonterm * gae_m_mile

            adv_win[t] = torch.where(is_full_mac, new_gae_mw, adv_win[t])
            adv_mile[t] = torch.where(is_full_mac, new_gae_mm, adv_mile[t])
            ret_win[t] = torch.where(is_full_mac, (new_gae_mw + v_win[t]).clamp(0.0, 1.0), ret_win[t])
            ret_mile[t] = torch.where(is_full_mac, (new_gae_mm + v_mile[t]).clamp(mile_min, mile_max), ret_mile[t])

            gae_m_win = torch.where(is_full_mac, new_gae_mw, gae_m_win)
            gae_m_mile = torch.where(is_full_mac, new_gae_mm, gae_m_mile)
            next_m_vwin = torch.where(is_full_mac, v_win[t], next_m_vwin)
            next_m_vmile = torch.where(is_full_mac, v_mile[t], next_m_vmile)
            m_nonterm = torch.where(is_full_mac, torch.ones_like(m_nonterm), m_nonterm)
            cum_r_win = cum_r_win * (1.0 - fm_f)
            cum_r_mile = cum_r_mile * (1.0 - fm_f)
            # Clear combat GAE when crossing back into Macro
            gae_c_win = gae_c_win * (1.0 - fm_f)
            gae_c_mile = gae_c_mile * (1.0 - fm_f)

        # --- B. Full-run Combat step: combat clock cuts cleanly at fight boundaries; macro clock accumulates rewards w/o decay! ---
        if is_full_cmb.any():
            # Accumulate any fight rewards into Macro clock without decaying gae_m!
            cum_r_win = torch.where(is_full_cmb, cum_r_win + rew_win[t], cum_r_win)
            cum_r_mile = torch.where(is_full_cmb, cum_r_mile + rew_mile[t], cum_r_mile)

            # Combat clock: bootstrap from next_v (which is V_macro(s_post_combat) when combat_ended==1 and !done!)
            carry_c = ((~done_b) & (~cend_b)).float()
            d_cw = rew_win[t] + next_vw * nonterm - v_win[t]
            d_cm = rew_mile[t] + next_vm * nonterm - v_mile[t]
            new_gae_cw = d_cw + lam_combat * carry_c * gae_c_win
            new_gae_cm = d_cm + lam_combat * carry_c * gae_c_mile

            adv_win[t] = torch.where(is_full_cmb, new_gae_cw, adv_win[t])
            adv_mile[t] = torch.where(is_full_cmb, new_gae_cm, adv_mile[t])
            ret_win[t] = torch.where(is_full_cmb, (new_gae_cw + v_win[t]).clamp(0.0, 1.0), ret_win[t])
            ret_mile[t] = torch.where(is_full_cmb, (new_gae_cm + v_mile[t]).clamp(mile_min, mile_max), ret_mile[t])

            gae_c_win = torch.where(is_full_cmb, new_gae_cw, gae_c_win)
            gae_c_mile = torch.where(is_full_cmb, new_gae_cm, gae_c_mile)

        # --- C. Combat Practice step: single-combat / DoubleBoss V_combat clock ---
        if is_prac.any():
            d_p = rew_combat[t] + next_vc * nonterm - v_combat[t]
            new_gae_p = d_p + lam_combat * nonterm * gae_p
            adv_prac[t] = torch.where(is_prac, new_gae_p, adv_prac[t])
            ret_combat[t] = torch.where(is_prac, (new_gae_p + v_combat[t]).clamp(combat_min, combat_max), ret_combat[t])
            gae_p = torch.where(is_prac, new_gae_p, gae_p)

    return {
        "adv_win": adv_win,
        "adv_mile": adv_mile,
        "adv_prac": adv_prac,
        "ret_win": ret_win,
        "ret_mile": ret_mile,
        "ret_combat": ret_combat,
    }


def compute_combat_end_hp_targets(
    is_macro: torch.Tensor,            # (T, N) uint8
    dones: torch.Tensor,               # (T, N) uint8
    combat_ended: torch.Tensor,        # (T, N) uint8
    combat_end_hp_frac: torch.Tensor,  # (T, N) float32 (-1 if not ended, [0,1] if ended)
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact backward propagation of post-combat HP fraction target y_hp in [0, 1] to every step
    of the combat that ended at `combat_ended == 1`.
    - Masked out (`mask = 0`) for macro steps and truncated combats at rollout boundary T-1.
    - Handles Pool 3 consecutive DoubleBoss (Boss 1 end -> Boss 2 end) and auto-resets cleanly!
    """
    T, N = is_macro.shape
    hp_target = torch.zeros((T, N), dtype=torch.float32)
    hp_mask = torch.zeros((T, N), dtype=torch.float32)

    cur_target = torch.zeros((N,), dtype=torch.float32)
    has_target = torch.zeros((N,), dtype=torch.bool)

    for t in reversed(range(T)):
        done_b = dones[t].ne(0)
        cend_b = combat_ended[t].ne(0)
        is_mac = is_macro[t].ne(0)
        is_cbt = ~is_mac

        # Crossing backward over an episode boundary clears future episode's combat target
        if done_b.any():
            has_target = has_target & (~done_b)
        # If a combat ended on step t, latch its exact post-combat HP fraction
        if cend_b.any():
            valid_hp = cend_b & (combat_end_hp_frac[t] >= 0.0)
            cur_target = torch.where(valid_hp, combat_end_hp_frac[t].clamp(0.0, 1.0), cur_target)
            has_target = torch.where(valid_hp, torch.ones_like(has_target), has_target)

        assign_m = is_cbt & has_target
        if assign_m.any():
            hp_target[t] = torch.where(assign_m, cur_target, hp_target[t])
            hp_mask[t] = torch.where(assign_m, torch.ones_like(hp_mask[t]), hp_mask[t])

        # Leaving combat going backward clears target so earlier combats don't inherit later ones
        if is_mac.any():
            has_target = has_target & (~is_mac)

    return hp_target, hp_mask


def normalize_masked_global(
    vals: torch.Tensor,
    mask: torch.Tensor,
    world: int,
    device: torch.device,
) -> torch.Tensor:
    """Global mean/std normalization strictly over masked elements (safe when mask is empty)."""
    m = mask.float()
    cnt = float(m.sum().item())
    s1 = float((vals * m).sum().item())
    s2 = float(((vals * vals) * m).sum().item())
    if world > 1 and dist.is_initialized():
        st = torch.tensor([s1, s2, cnt], dtype=torch.float64, device=device)
        dist.all_reduce(st, op=dist.ReduceOp.SUM)
        s1, s2, cnt = float(st[0].item()), float(st[1].item()), float(st[2].item())
    if cnt <= 1.0:
        return torch.zeros_like(vals)
    mean = s1 / cnt
    var = max(0.0, s2 / cnt - mean * mean)
    return ((vals - mean) / (math.sqrt(var) + 1e-8)) * m
