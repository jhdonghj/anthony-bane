#!/usr/bin/env python3
"""
Comprehensive Unit & Adversarial Verification Suite for E2E v3:
  1. C++ native T=48 encoder, read-only RunState, 304 PowerId attachment, zero bag truncation
  2. Strict Permutation Equivariance (Hand, Enemies+EnemyPowers, PowerMap Order, Offers, Relics+3-Pile Shuffle)
     on BOTH d=256 and d=384!
  3. Strict No-S/L Actor-Critic Isolation (Policy 100% blind to priv_* & has_priv; has_priv=0 100% blind to priv_*)
  4. Feature Ablation Switch Verification (power_attach, boss_preview, pile_split, conseq_1ply, pos_equivariant)
  5. Post-Combat HP Aux Target Exactness (Normal win, Death, DoubleBoss, Auto-Reset, Rollout Truncation)
  6. Staged & Plateau Batch-Doubling / LR-Halving Scheduler Verification
  7. Gradient Flow & Zero Unused-DDP-Param Check across ALL presets (even under has_priv=0 & hp_mask=0)
  8. End-to-End v3 PPO Trainer Smoke + Staged Batch-Doubling + Auto-Resume Test
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sts2.env.vec_env import E2Ev3VectorEnv
from sts2.model.transformer import E2Ev3EntityTransformer, E2Ev3ModelConfig
from sts2.train.muon import HybridMuonAdamW, split_muon_adamw_params
from sts2.train.gae import compute_combat_end_hp_targets
from sts2.train.ppo import _ppo_v3_loss_impl
from sts2.train.scheduler import StagedPlateauScheduler


def _forward_obs(
    model: E2Ev3EntityTransformer,
    obs: dict[str, torch.Tensor],
    use_priv: bool = False,
    has_priv_val: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = obs["globals"].shape[0]
    hp = torch.full((B,), has_priv_val, dtype=torch.float32) if use_priv else None
    pg = obs.get("priv_globals") if use_priv else None
    ptt = obs.get("priv_tok_types") if use_priv else None
    pte = obs.get("priv_tok_eids") if use_priv else None
    ptf = obs.get("priv_tok_feats") if use_priv else None
    logits, vw, vm, vc, ahp = model(
        obs["globals"], obs["relics"],
        obs["act_types"], obs["act_eids"], obs["act_feats"],
        obs["deck_eids"], obs["deck_counts"], obs["deck_meta"], obs["relic_eids"],
        obs["p_pwr_ids"], obs["p_pwr_amts"],
        obs["e_pwr_tok"], obs["e_pwr_ids"], obs["e_pwr_amts"],
        obs["cand_mask"], obs["cand_src"], obs["cand_dst"], obs["cand_sem"], obs["cand_feats"],
        obs["is_macro"],
        pg, ptt, pte, ptf, hp,
    )
    v_win, v_mile, v_combat = model.expected_values(vw, vm, vc)
    return logits, v_win, v_mile, v_combat, torch.sigmoid(ahp.float())


def _cand_semantic_key_v3(obs: dict[str, torch.Tensor], env_idx: int, c: int) -> tuple:
    src = int(obs["cand_src"][env_idx, c].item())
    dst = int(obs["cand_dst"][env_idx, c].item())
    sem = int(obs["cand_sem"][env_idx, c].item())

    def tok_sig(seq_idx: int) -> tuple:
        if seq_idx < 7:
            return ("FIXED", seq_idx)
        ai = seq_idx - 7
        tt = int(obs["act_types"][env_idx, ai].item())
        te = int(obs["act_eids"][env_idx, ai].item())
        tf = tuple(round(float(x), 4) for x in obs["act_feats"][env_idx, ai].tolist())
        return (tt, te, tf)

    cf = tuple(round(float(x), 4) for x in obs["cand_feats"][env_idx, c].tolist())
    return (sem, tok_sig(src), tok_sig(dst), cf)


def _assert_equivariant_v3(
    label: str,
    model: E2Ev3EntityTransformer,
    obs1: dict[str, torch.Tensor],
    obs2: dict[str, torch.Tensor],
    atol: float = 1e-5,
) -> None:
    with torch.no_grad():
        l1, vw1, vm1, vc1, hp1 = _forward_obs(model, obs1, use_priv=True, has_priv_val=0.0)
        l2, vw2, vm2, vc2, hp2 = _forward_obs(model, obs2, use_priv=True, has_priv_val=0.0)
        l1_p, *_ = _forward_obs(model, obs1, use_priv=True, has_priv_val=1.0)
        l2_p, *_ = _forward_obs(model, obs2, use_priv=True, has_priv_val=1.0)
    assert float((l1 - l1_p).abs().max()) == 0.0 and float((l2 - l2_p).abs().max()) == 0.0, (
        f"{label}: Policy logits changed under has_priv=1!"
    )

    dv = max(
        float((vw1 - vw2).abs().max().item()),
        float((vm1 - vm2).abs().max().item()),
        float((vc1 - vc2).abs().max().item()),
        float((hp1 - hp2).abs().max().item()),
    )
    assert dv < atol, f"{label}: Value/AuxHP NOT invariant! max|dV|={dv:.2e}"

    m1 = obs1["cand_mask"][0].nonzero(as_tuple=False).squeeze(-1).tolist()
    m2 = obs2["cand_mask"][0].nonzero(as_tuple=False).squeeze(-1).tolist()
    assert len(m1) == len(m2) and len(m1) >= 2, f"{label}: Candidate count mismatch {len(m1)} vs {len(m2)}"

    map1: dict[tuple, list[float]] = {}
    for c in m1:
        map1.setdefault(_cand_semantic_key_v3(obs1, 0, c), []).append(float(l1[0, c].item()))
    map2: dict[tuple, list[float]] = {}
    for c in m2:
        map2.setdefault(_cand_semantic_key_v3(obs2, 0, c), []).append(float(l2[0, c].item()))

    assert set(map1.keys()) == set(map2.keys()), f"{label}: Candidate key sets differ!"
    max_dl = 0.0
    for k in map1:
        v1, v2 = sorted(map1[k]), sorted(map2[k])
        for a, b in zip(v1, v2):
            max_dl = max(max_dl, abs(a - b))
    assert max_dl < atol, f"{label}: Candidate logits NOT equivariant! max_dl={max_dl:.2e}"
    print(f"   - {label}: PASS (n_cands={len(m1)}, max|dLogit|={max_dl:.2e}, max|dV|={dv:.2e})")


def test_cpp_unit_tests() -> None:
    res = subprocess.run([str(ROOT / "build" / "test_env_unit")], capture_output=True, text=True, check=False)
    print(f"[1/8] C++ Unit Tests: {res.stdout.strip()}")
    assert res.returncode == 0, f"C++ test_env_unit failed:\n{res.stdout}\n{res.stderr}"


def test_permutation_and_power_equivariance() -> None:
    print("[2/8] Strict Permutation & Power-Attachment Equivariance (v3_d256 & v3_d384):")
    torch.manual_seed(777)
    env = E2Ev3VectorEnv(n_envs=2, seed=42, ascension=10, auto_reset=False, emit_priv=True)

    for preset in ("v3_d256", "v3_d384"):
        model = E2Ev3EntityTransformer(E2Ev3ModelConfig.from_preset(preset)).eval()

        # A. Hand reversal
        env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)
        obs1 = {k: v.clone() for k, v in env.refresh_obs().items()}
        env.lib.e2e_v3_test_reverse_hand(env._vec, 0)
        obs2 = {k: v.clone() for k, v in env.refresh_obs().items()}
        _assert_equivariant_v3(f"{preset} Hand Reversal", model, obs1, obs2)

        # B. Enemy reversal (with distinct non-hardcoded powers attached per enemy!)
        env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)
        obs1 = {k: v.clone() for k, v in env.refresh_obs().items()}
        env.lib.e2e_v3_test_reverse_enemies(env._vec, 0)
        obs2 = {k: v.clone() for k, v in env.refresh_obs().items()}
        _assert_equivariant_v3(f"{preset} Enemy+Power Reversal", model, obs1, obs2)

        # C. PowerMap slot order reversal (Player + all Enemies)
        env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)
        obs1 = {k: v.clone() for k, v in env.refresh_obs().items()}
        env.lib.e2e_v3_test_reverse_powers(env._vec, 0)
        obs2 = {k: v.clone() for k, v in env.refresh_obs().items()}
        _assert_equivariant_v3(f"{preset} PowerMap Slot Reversal", model, obs1, obs2)

        # D. Card Reward offer reversal
        env.lib.e2e_v3_test_setup_card_reward(env._vec, 0)
        obs1 = {k: v.clone() for k, v in env.refresh_obs().items()}
        env.lib.e2e_v3_test_reverse_offers(env._vec, 0)
        obs2 = {k: v.clone() for k, v in env.refresh_obs().items()}
        _assert_equivariant_v3(f"{preset} Card Reward Offer Reversal", model, obs1, obs2)

        # E. Relic reverse + 3-pile shuffle (Strict No-S/L when has_priv=0!)
        env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)
        obs1 = {k: v.clone() for k, v in env.refresh_obs().items()}
        env.lib.e2e_v3_test_reverse_relics_and_shuffle_piles(env._vec, 0, 99999)
        obs2 = {k: v.clone() for k, v in env.refresh_obs().items()}
        _assert_equivariant_v3(f"{preset} Relic+3-Pile Shuffle (No-S/L)", model, obs1, obs2)
    env.close()


def test_strict_nosl_isolation() -> None:
    print("[3/8] Strict No-S/L Actor-Critic Isolation Check:")
    torch.manual_seed(123)
    env = E2Ev3VectorEnv(n_envs=2, seed=42, ascension=10, auto_reset=False, emit_priv=True)
    env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)
    obs = {k: v.clone() for k, v in env.refresh_obs().items()}

    # Construct corrupted privileged state (completely different draw order / globals)
    obs_corrupt = {k: v.clone() for k, v in obs.items()}
    obs_corrupt["priv_globals"] = torch.randn_like(obs["priv_globals"]) * 5.0
    obs_corrupt["priv_tok_feats"] = torch.randn_like(obs["priv_tok_feats"]) * 5.0
    obs_corrupt["priv_tok_eids"] = torch.randint(1, 700, obs["priv_tok_eids"].shape, dtype=torch.int32)

    model = E2Ev3EntityTransformer(E2Ev3ModelConfig.from_preset("v3_d256")).eval()
    with torch.no_grad():
        l_none, vw_none, vm_none, vc_none, hp_none = _forward_obs(model, obs, use_priv=False)
        l_z0, vw_z0, vm_z0, vc_z0, hp_z0 = _forward_obs(model, obs, use_priv=True, has_priv_val=0.0)
        l_zc0, vw_zc0, vm_zc0, vc_zc0, hp_zc0 = _forward_obs(model, obs_corrupt, use_priv=True, has_priv_val=0.0)
        l_p1, vw_p1, vm_p1, vc_p1, hp_p1 = _forward_obs(model, obs, use_priv=True, has_priv_val=1.0)
        l_pc1, vw_pc1, vm_pc1, vc_pc1, hp_pc1 = _forward_obs(model, obs_corrupt, use_priv=True, has_priv_val=1.0)

    # 1) Policy logits MUST be bit-identical across ALL 5 calls!
    assert float((l_none - l_z0).abs().max()) == 0.0
    assert float((l_none - l_zc0).abs().max()) == 0.0
    assert float((l_none - l_p1).abs().max()) == 0.0
    assert float((l_none - l_pc1).abs().max()) == 0.0

    # 2) When has_priv=0 (or priv=None), Value & AuxHP MUST be bit-identical even with garbage priv_*!
    assert float((vw_none - vw_z0).abs().max()) == 0.0
    assert float((vw_none - vw_zc0).abs().max()) == 0.0
    assert float((vm_none - vm_zc0).abs().max()) == 0.0
    assert float((vc_none - vc_zc0).abs().max()) == 0.0
    assert float((hp_none - hp_zc0).abs().max()) == 0.0

    # 3) When has_priv=1, Value/AuxHP MUST actually respond to privileged state!
    diff_priv = max(
        float((vw_p1 - vw_pc1).abs().max()),
        float((vm_p1 - vm_pc1).abs().max()),
        float((vc_p1 - vc_pc1).abs().max()),
        float((hp_p1 - hp_pc1).abs().max()),
    )
    assert diff_priv > 1e-4, f"Privileged critic ignored priv_* when has_priv=1! diff={diff_priv}"
    env.close()
    print(f"   - Policy leak=0.0, has_priv=0 leak=0.0, has_priv=1 sensitivity={diff_priv:.4f}: PASS")


def test_ablation_switches() -> None:
    print("[4/8] Controlled Feature Ablation Switches Verification:")
    torch.manual_seed(99)
    env = E2Ev3VectorEnv(n_envs=2, seed=42, ascension=10, auto_reset=False, emit_priv=True)
    env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)
    obs = {k: v.clone() for k, v in env.refresh_obs().items()}

    # A. Power attachment toggle: change non-hardcoded enemy power amount (CURL_UP_POWER)
    obs_pwr_mod = {k: v.clone() for k, v in obs.items()}
    obs_pwr_mod["e_pwr_amts"] = obs["e_pwr_amts"] + 25
    m_on = E2Ev3EntityTransformer(E2Ev3ModelConfig.from_preset("v3_d256")).eval()
    m_off = E2Ev3EntityTransformer(E2Ev3ModelConfig.from_preset("v2ad_priv256")).eval()
    with torch.no_grad():
        l_on1, *_ = _forward_obs(m_on, obs)
        l_on2, *_ = _forward_obs(m_on, obs_pwr_mod)
        l_off1, *_ = _forward_obs(m_off, obs)
        l_off2, *_ = _forward_obs(m_off, obs_pwr_mod)
    assert float((l_on1 - l_on2).abs().max()) > 1e-4, "use_power_attach=True did not react to power change!"
    assert float((l_off1 - l_off2).abs().max()) == 0.0, "use_power_attach=False leaked power change!"

    # B. Baseline switches: boss_preview=False, pile_split=False, conseq_1ply=False (tested on combat env 0!)
    m_base = E2Ev3EntityTransformer(E2Ev3ModelConfig.from_preset("baseline_ad256")).eval()
    obs_mod = {k: v.clone() for k, v in obs.items()}
    # Move all draw cards into discard (keeps FullDeck c0+c1+c2 identical!) + mutate globals[104:116] + combat cand_feats
    obs_mod["deck_counts"][0, :, 1] = obs["deck_counts"][0, :, 0]
    obs_mod["deck_counts"][0, :, 0] = 0
    obs_mod["globals"][0, 104:116] = 9.99
    obs_mod["cand_feats"][0] = torch.randn_like(obs["cand_feats"][0]) * 3.0
    boss_mask = obs["act_types"][0] == 10
    assert boss_mask.any(), "Expected boss preview token in combat obs"
    obs_mod["act_eids"][0] = torch.where(boss_mask, torch.full_like(obs["act_eids"][0], 750), obs["act_eids"][0])
    with torch.no_grad():
        lb1, vwb1, *_ = _forward_obs(m_base, obs)
        lb2, vwb2, *_ = _forward_obs(m_base, obs_mod)
    assert float((lb1[0] - lb2[0]).abs().max()) < 1e-6 and float((vwb1[0] - vwb2[0]).abs().max()) < 1e-6, (
        f"Baseline failed to mask boss_preview / pile_split / conseq_1ply! dL={(lb1[0]-lb2[0]).abs().max():.2e}, dV={(vwb1[0]-vwb2[0]).abs().max():.2e}"
    )

    # Verify full model DOES react to pile_split & conseq_1ply & boss_preview on env 0
    with torch.no_grad():
        lf1, *_ = _forward_obs(m_on, obs)
        lf2, *_ = _forward_obs(m_on, obs_mod)
    assert float((lf1[0] - lf2[0]).abs().max()) > 1e-3, "Full v3_d256 did not react to pile/boss/1ply changes!"

    # C. Bug 2 regression: baseline_ad256 (use_pile_split=False) MUST preserve macro globals[114:116] (DSEL_ENCHANT)
    obs_mac = {k: v.clone() for k, v in obs.items()}
    obs_mac["is_macro"][:] = 1
    obs_mac_mod = {k: v.clone() for k, v in obs_mac.items()}
    obs_mac_mod["globals"][:, 114] = 0.75
    obs_mac_mod["globals"][:, 115] = 0.50
    with torch.no_grad():
        lm1, vwm1, *_ = _forward_obs(m_base, obs_mac)
        lm2, vwm2, *_ = _forward_obs(m_base, obs_mac_mod)
    assert float((lm1 - lm2).abs().max()) > 1e-4 or float((vwm1 - vwm2).abs().max()) > 1e-4, (
        "baseline_ad256 wrongly zeroed macro globals[114:116] (deck_sel_enchant_id/amt)!"
    )
    env.close()
    print("   - Power attach, Boss preview, Pile split (combat-only!), 1-ply conseq switches all verified: PASS")


def test_aux_hp_targets() -> None:
    print("[5/8] Post-Combat HP Aux Target Exactness Check:")
    # T=10, N=1:
    # t=0: Macro -> mask=0
    # t=1..2: Combat 1 win with hp=0.75 (t=2: cend=1, done=0) -> target=0.75, mask=1
    # t=3: Macro -> mask=0
    # t=4..5: DoubleBoss Boss 1 win with hp=0.60 (t=5: cend=1, done=0) -> target=0.60, mask=1
    # t=6..7: DoubleBoss Boss 2 death with hp=0.0 (t=7: cend=1, done=1) -> target=0.0, mask=1
    # t=8..9: New combat truncated at rollout end (cend=0) -> mask=0
    T, N = 10, 1
    is_macro = torch.zeros((T, N), dtype=torch.uint8)
    dones = torch.zeros((T, N), dtype=torch.uint8)
    cend = torch.zeros((T, N), dtype=torch.uint8)
    cend_hp = torch.full((T, N), -1.0)

    is_macro[0, 0] = 1
    cend[2, 0] = 1; cend_hp[2, 0] = 0.75
    is_macro[3, 0] = 1
    cend[5, 0] = 1; cend_hp[5, 0] = 0.60
    cend[7, 0] = 1; dones[7, 0] = 1; cend_hp[7, 0] = 0.0

    tgt, msk = compute_combat_end_hp_targets(is_macro, dones, cend, cend_hp)
    expected_msk = [0, 1, 1, 0, 1, 1, 1, 1, 0, 0]
    expected_tgt = [0.0, 0.75, 0.75, 0.0, 0.60, 0.60, 0.0, 0.0, 0.0, 0.0]
    for t in range(T):
        assert int(msk[t, 0].item()) == expected_msk[t], f"t={t} mask={msk[t,0]} != {expected_msk[t]}"
        assert abs(float(tgt[t, 0].item()) - expected_tgt[t]) < 1e-6, f"t={t} tgt={tgt[t,0]} != {expected_tgt[t]}"
    print("   - Normal win, DoubleBoss B1->B2, Death, Macro, Rollout Truncation: PASS")


def test_scheduler() -> None:
    print("[6/8] Staged & Plateau Batch-Doubling / LR-Halving Scheduler Check:")
    s_st = StagedPlateauScheduler(
        mode="staged",
        batch_stages=[32768, 65536, 131072],
        batch_milestones=[0, 1_500_000_000, 3_500_000_000],
        lr_stages=[2e-4, 1e-4, 5e-5, 2.5e-5, 1e-5],
        lr_milestones=[0, 1_500_000_000, 3_000_000_000, 4_200_000_000, 5_200_000_000],
        total_steps=6_000_000_000,
        lr_warmup_updates=10,
    )
    assert s_st.get_batch_and_lr(10, 0)[:2] == (32768, 2e-4)
    assert s_st.get_batch_and_lr(100, 1_600_000_000)[:2] == (65536, 1e-4)
    assert s_st.get_batch_and_lr(200, 3_600_000_000)[:2] == (131072, 5e-5)
    assert s_st.get_batch_and_lr(300, 5_500_000_000)[:2] == (131072, 1e-5)

    s_pl = StagedPlateauScheduler(
        mode="plateau",
        batch_stages=[32768, 65536],
        batch_milestones=[0],
        lr_stages=[2e-4, 1e-4],
        lr_milestones=[0],
        total_steps=6_000_000_000,
        lr_warmup_updates=0,
        plateau_patience=2,
        plateau_min_delta=0.005,
        plateau_min_steps=100,
    )
    s_pl.on_eval(0.20, 200)
    s_pl.on_eval(0.201, 300)
    ev1 = s_pl.on_eval(0.202, 400)
    assert "BatchDoubled" in ev1 and s_pl.get_batch_and_lr(50, 400)[:2] == (65536, 2e-4)
    s_pl.on_eval(0.202, 500)
    ev2 = s_pl.on_eval(0.202, 600)
    assert "LRHalved" in ev2 and s_pl.get_batch_and_lr(60, 600)[:2] == (65536, 1e-4)
    sd = s_pl.state_dict()
    s_pl2 = StagedPlateauScheduler("plateau", [32768, 65536], [0], [2e-4, 1e-4], [0], 6_000_000_000, 0)
    s_pl2.load_state_dict(sd)
    assert s_pl2.get_batch_and_lr(60, 600)[:2] == (65536, 1e-4)

    s_cos = StagedPlateauScheduler(
        mode="cosine",
        batch_stages=[32768],
        batch_milestones=[0],
        lr_stages=[2e-4],
        lr_milestones=[0],
        total_steps=1000,
        lr_warmup_updates=0,
        min_lr=1e-5,
    )
    b0, lr0, _, _ = s_cos.get_batch_and_lr(1, 0)
    b_mid, lr_mid, _, _ = s_cos.get_batch_and_lr(2, 500)
    b_end, lr_end, _, _ = s_cos.get_batch_and_lr(3, 1000)
    assert (b0, b_mid, b_end) == (32768, 32768, 32768)
    assert abs(lr0 - 2e-4) < 1e-12 and abs(lr_mid - 1.05e-4) < 1e-12 and abs(lr_end - 1e-5) < 1e-12
    print("   - Staged milestones, Plateau batch->LR progression, Cosine decay, and state_dict resume: PASS")


def test_presets_grads_and_muon() -> None:
    print("[7/8] All Presets Param Budgets, HybridMuon Split & Zero Unused-DDP-Param Edge Cases:")
    env = E2Ev3VectorEnv(n_envs=4, seed=11, ascension=10, auto_reset=True, emit_priv=True)
    env.lib.e2e_v3_test_setup_combat_with_powers(env._vec, 0, 1)  # mixed combat + macro batch!
    obs = env.refresh_obs()
    for preset in ("baseline_ad256", "v2ad_priv256", "v3_d256", "v3_d384", "v3_d512"):
        cfg = E2Ev3ModelConfig.from_preset(preset)
        m = E2Ev3EntityTransformer(cfg)
        n_p = sum(p.numel() for p in m.parameters())
        mu_p, ad_p = split_muon_adamw_params(m)
        assert len(mu_p) > 0 and len(ad_p) > 0 and len(mu_p) + len(ad_p) == len(list(m.parameters()))
        opt = HybridMuonAdamW(mu_p, ad_p, lr=2e-4)

        # Edge case: ALL has_priv=0 AND ALL hp_mask=0 -> EVERY param MUST still receive a .grad tensor for DDP!
        logits, vw, vm, vc, ahp = m(
            obs["globals"], obs["relics"],
            obs["act_types"], obs["act_eids"], obs["act_feats"],
            obs["deck_eids"], obs["deck_counts"], obs["deck_meta"], obs["relic_eids"],
            obs["p_pwr_ids"], obs["p_pwr_amts"],
            obs["e_pwr_tok"], obs["e_pwr_ids"], obs["e_pwr_amts"],
            obs["cand_mask"], obs["cand_src"], obs["cand_dst"], obs["cand_sem"], obs["cand_feats"],
            obs["is_macro"],
            obs["priv_globals"], obs["priv_tok_types"], obs["priv_tok_eids"], obs["priv_tok_feats"],
            torch.zeros(4),
        )
        loss, *_ = _ppo_v3_loss_impl(
            logits, vw, vm, vc, ahp,
            torch.zeros(4, dtype=torch.long), torch.zeros(4), torch.ones(4),
            torch.zeros(4), torch.zeros(4), torch.zeros(4),
            torch.zeros(4), torch.zeros(4),  # hp_mask ALL ZEROS!
            torch.zeros(4), obs["is_macro"].float(),
            0.2, 0.5, 0.25 if cfg.use_aux_hp else 0.0,
            torch.tensor(0.003), torch.tensor(0.015), torch.tensor(1.0),
            cfg.mile_min, cfg.mile_max, cfg.mile_bins,
            cfg.combat_min, cfg.combat_max, cfg.combat_bins,
        )
        loss.backward()
        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"{preset}: Unexpected None grads (DDP risk): {missing}"
        opt.step()
        print(f"   - {preset:15s}: params={n_p:>10,} | muon={len(mu_p)} adamw={len(ad_p)} | DDP-safe: PASS")
    env.close()


def test_e2e_v3_trainer_smoke() -> None:
    print("[8/8] End-to-End v3 PPO Trainer Smoke + Staged Batch-Doubling + Auto-Resume Test:")
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable,
            str(ROOT / "python" / "sts2" / "train" / "ppo.py"),
            "--smoke-test",
            "--save-dir", td,
            "--resume", "",
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        assert proc.returncode == 0, f"Smoke test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert (Path(td) / "config.json").is_file()
        assert (Path(td) / "metrics.jsonl").is_file()
        ckpt = torch.load(Path(td) / "latest.pt", map_location="cpu", weights_only=False)
        assert int(ckpt["update"]) == 2 and "scheduler" in ckpt

        cmd_res = [
            sys.executable,
            str(ROOT / "python" / "sts2" / "train" / "ppo.py"),
            "--preset", "tiny", "--n-envs", "32", "--rollout-steps", "32",
            "--microbatch-size", "128", "--batch-stages", "256,512", "--batch-milestones", "0,1024",
            "--lr-stages", "2e-4,1e-4", "--lr-milestones", "0,1024", "--ppo-epochs", "2",
            "--no-compile", "--no-async-rollout", "--total-steps", "4096",
            "--log-every-updates", "1", "--save-every-updates", "2", "--eval-every-updates", "2",
            "--eval-episodes", "8", "--eval-envs", "8",
            "--save-dir", td, "--resume", "auto",
        ]
        proc2 = subprocess.run(cmd_res, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
        assert proc2.returncode == 0, f"Resume test failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        assert "RESUMED upd=2" in proc2.stdout, f"Missing RESUMED banner:\n{proc2.stdout}"
        ckpt2 = torch.load(Path(td) / "latest.pt", map_location="cpu", weights_only=False)
        assert int(ckpt2["update"]) == 4 and int(ckpt2["scheduler"]["batch_stage_idx"]) == 1
    print("   - Smoke + Staged Batch-Doubling + Auto-Resume: PASS")


if __name__ == "__main__":
    test_cpp_unit_tests()
    test_permutation_and_power_equivariance()
    test_strict_nosl_isolation()
    test_ablation_switches()
    test_aux_hp_targets()
    test_scheduler()
    test_presets_grads_and_muon()
    test_e2e_v3_trainer_smoke()
    print("\nALL E2E v3 VERIFICATION TESTS PASSED!")
