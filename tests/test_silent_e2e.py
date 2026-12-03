#!/usr/bin/env python3
"""End-to-end Python integration tests for The Silent (VectorEnv, Transformer, Eval, Search, PPO)."""
from __future__ import annotations

import ctypes
import dataclasses
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sts2.env.vec_env import E2Ev3VectorEnv
from sts2.eval.deterministic import run_deterministic_eval_v3
from sts2.eval.search_eval import SearchEvaluatorV3, SearchSpecV3
from sts2.model.export_bin import export_e2e_v3_bin
from sts2.model.transformer import E2Ev3ModelConfig, E2Ev3EntityTransformer, act_v3_from_tensors


def _pick_legal(cand_mask: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    m = cand_mask.numpy()
    acts = np.zeros(m.shape[0], dtype=np.int32)
    for i in range(m.shape[0]):
        idx = np.flatnonzero(m[i])
        assert len(idx) > 0, f"Env {i} has 0 legal actions!"
        acts[i] = int(rng.choice(idx))
    return torch.from_numpy(acts)


def test_1_vec_env_silent_and_mixed() -> None:
    print("[1/8] VectorEnv Silent & Mixed character modes (rollouts + obs checks)...")
    rng = np.random.default_rng(1234)

    env_s = E2Ev3VectorEnv(n_envs=16, seed=777, ascension=10, auto_reset=True, emit_priv=True, character="silent")
    obs = env_s.obs_dict()
    assert torch.all(obs["globals"][:, 79] == 1.0), "Silent envs must set globals[:, 79] == 1.0"
    assert torch.allclose(obs["globals"][:, 23], torch.full((16,), 0.70), atol=1e-5), "Silent max_hp must be 70"
    assert torch.allclose(obs["globals"][:, 21], torch.full((16,), 0.56), atol=1e-5), "A10 Silent start hp must be 56"

    combats_seen = 0
    for _ in range(120):
        acts = _pick_legal(obs["cand_mask"], rng)
        obs, info = env_s.step(acts)
        assert torch.isfinite(obs["globals"]).all(), "Non-finite globals in Silent rollout"
        assert torch.isfinite(obs["act_feats"]).all(), "Non-finite act_feats in Silent rollout"
        assert torch.isfinite(obs["cand_feats"]).all(), "Non-finite cand_feats in Silent rollout"
        assert torch.all(obs["globals"][:, 79] == 1.0), "Silent character flag must persist across resets"
        combats_seen += int((obs["is_macro"] == 0).sum().item())
    assert combats_seen > 50, f"Expected many Silent combat steps, got {combats_seen}"
    env_s.close()

    env_m = E2Ev3VectorEnv(n_envs=32, seed=888, ascension=10, auto_reset=True, emit_priv=False, character="mixed")
    obs_m = env_m.obs_dict()
    is_sil = obs_m["globals"][:, 79] == 1.0
    n_sil = int(is_sil.sum().item())
    n_ic = 32 - n_sil
    assert n_sil > 0 and n_ic > 0, f"Mixed mode must contain both Ironclad & Silent (got IC={n_ic}, Sil={n_sil})"
    for _ in range(40):
        obs_m, _ = env_m.step(_pick_legal(obs_m["cand_mask"], rng))
        assert torch.isfinite(obs_m["globals"]).all()
    env_m.close()
    print(f"   -> PASS! Silent combats_seen={combats_seen}, Mixed split IC={n_ic}/Sil={n_sil}")


def test_2_model_forward_backward_silent() -> None:
    print("[2/8] Transformer forward/backward on Silent obs (Public & Priv Critic)...")
    torch.manual_seed(42)
    env = E2Ev3VectorEnv(n_envs=8, seed=101, ascension=10, auto_reset=True, emit_priv=True, character="silent")
    cfg = E2Ev3ModelConfig.from_preset("tiny")
    model = E2Ev3EntityTransformer(cfg)
    obs = env.obs_dict()

    for has_priv_val in (0.0, 1.0):
        hp = torch.full((8,), has_priv_val, dtype=torch.float32)
        logits, vw, vm, vc, ahp = model(
            obs["globals"], obs["relics"],
            obs["act_types"], obs["act_eids"], obs["act_feats"],
            obs["deck_eids"], obs["deck_counts"], obs["deck_meta"], obs["relic_eids"],
            obs["p_pwr_ids"], obs["p_pwr_amts"],
            obs["e_pwr_tok"], obs["e_pwr_ids"], obs["e_pwr_amts"],
            obs["cand_mask"], obs["cand_src"], obs["cand_dst"], obs["cand_sem"], obs["cand_feats"],
            obs["is_macro"],
            obs["priv_globals"], obs["priv_tok_types"], obs["priv_tok_eids"], obs["priv_tok_feats"],
            hp,
        )
        assert torch.isfinite(vw).all() and torch.isfinite(vm).all() and torch.isfinite(vc).all() and torch.isfinite(ahp).all()
        valid_logits = logits[obs["cand_mask"].bool()]
        assert torch.isfinite(valid_logits).all()
        loss = valid_logits.mean() + vw.mean() + vm.mean() + vc.mean() + ahp.mean()
        model.zero_grad(set_to_none=True)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"

    acts, _, _, _, _ = act_v3_from_tensors(
        model, model.mile_support, model.combat_support,
        obs["globals"], obs["relics"],
        obs["act_types"], obs["act_eids"], obs["act_feats"],
        obs["deck_eids"], obs["deck_counts"], obs["deck_meta"], obs["relic_eids"],
        obs["p_pwr_ids"], obs["p_pwr_amts"],
        obs["e_pwr_tok"], obs["e_pwr_ids"], obs["e_pwr_amts"],
        obs["cand_mask"], obs["cand_src"], obs["cand_dst"], obs["cand_sem"], obs["cand_feats"],
        obs["is_macro"],
        deterministic=True,
    )
    assert obs["cand_mask"][torch.arange(8), acts].all(), "Model chose illegal Silent action!"
    env.close()
    print("   -> PASS! Public + Priv forward/backward and legal greedy action verified.")


def test_3_deterministic_eval_silent() -> None:
    print("[3/8] Deterministic 0-ply evaluation harness on Silent...")
    torch.manual_seed(7)
    cfg = E2Ev3ModelConfig.from_preset("tiny")
    model = E2Ev3EntityTransformer(cfg)
    eval_env = E2Ev3VectorEnv(n_envs=4, seed=202, ascension=10, auto_reset=True, emit_priv=False, character="silent")
    res = run_deterministic_eval_v3(
        model=model,
        mile_support=model.mile_support,
        combat_support=model.combat_support,
        eval_env=eval_env,
        target_episodes_global=4,
        eval_seed=5555,
        rank=0,
        world=1,
        device=torch.device("cpu"),
        amp_dtype=None,
        max_steps_per_ep=400,
    )
    eval_env.close()
    assert res["eval_episodes"] == 4 and np.isfinite(res["eval_avg_floor"]), f"Bad eval stats: {res}"
    print(f"   -> PASS! Silent 0-ply eval: eps={res['eval_episodes']}, avg_floor={res['eval_avg_floor']:.2f}")


def test_4_search_eval_silent() -> None:
    print("[4/8] Hybrid PIMC-MCTS + Lethal SearchEvaluatorV3 on Silent...")
    torch.manual_seed(9)
    cfg = E2Ev3ModelConfig.from_preset("tiny")
    model = E2Ev3EntityTransformer(cfg)
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "tiny_silent.pt"
        torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "ema_model": model.state_dict()}, ckpt_path)
        ev = SearchEvaluatorV3(ckpt_path=str(ckpt_path), device=torch.device("cpu"), use_ema=False, use_bf16=False)
        spec = SearchSpecV3(
            name="SilentSearchSmoke",
            trigger="all",
            n_worlds=2,
            sims_per_world=4,
            use_tt=1,
            use_lethal=1,
            use_loop_ff=1,
        )
        res = ev.run_multi_seed(
            spec=spec,
            seeds=[12345],
            eps_per_seed=4,
            n_envs=4,
            ascension=10,
            max_steps=250,
            warmup=False,
            character="silent",
        )
    assert res["n_eps"] == 4 and res["searched_decisions"] > 0, f"Expected Silent search decisions, got {res}"
    print(
        f"   -> PASS! Silent Search Eval: eps={res['n_eps']}, searched={res['searched_decisions']}, "
        f"lethal={res['lethal_hits']}, tt={res['tt_hits']}/{res['tt_lookups']}"
    )


def test_5_ppo_train_cli_silent() -> None:
    print("[5/8] End-to-end PPO CLI training smoke test (--character silent)...")
    with tempfile.TemporaryDirectory() as td:
        env_vars = os.environ.copy()
        env_vars["PYTHONPATH"] = str(ROOT / "python")
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable,
            "-m",
            "sts2.train.ppo",
            "--preset", "tiny",
            "--character", "silent",
            "--n-envs", "8",
            "--rollout-steps", "16",
            "--total-steps", "128",
            "--microbatch-size", "64",
            "--ppo-epochs", "1",
            "--batch-stages", "128",
            "--eval-every-updates", "1",
            "--eval-episodes", "4",
            "--eval-envs", "4",
            "--save-dir", td,
        ]
        proc = subprocess.run(cmd, env=env_vars, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, f"Silent PPO CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        metrics_p = Path(td) / "metrics.jsonl"
        assert metrics_p.exists() and metrics_p.stat().st_size > 0, "metrics.jsonl not written"
        for name in ("latest.pt", "best.pt"):
            ck_p = Path(td) / name
            assert ck_p.exists(), f"{name} not written"
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            assert ck.get("character") == "silent", f"{name} missing character='silent': {ck.get('character')!r}"
        # Verify cross-character --resume auto fails loudly
        bad_cmd = [
            sys.executable, "-m", "sts2.train.ppo",
            "--preset", "tiny", "--character", "ironclad",
            "--n-envs", "8", "--rollout-steps", "16", "--total-steps", "256",
            "--microbatch-size", "64", "--ppo-epochs", "1", "--batch-stages", "128",
            "--save-dir", td, "--resume", "auto",
        ]
        bad_proc = subprocess.run(bad_cmd, env=env_vars, capture_output=True, text=True, timeout=60)
        assert bad_proc.returncode != 0 and "Character mismatch" in bad_proc.stderr, (
            f"Expected ValueError on cross-character PPO resume, got rc={bad_proc.returncode}\nSTDERR:\n{bad_proc.stderr}"
        )
    print("   -> PASS! Silent PPO CLI completed 1 full update + Silent eval + character-tag guard cleanly.")


def test_6_silent_permutation_equivariance_and_nosl() -> None:
    print("[6/8] Silent Permutation Equivariance & Strict No-S/L Actor-Critic Isolation...")
    torch.manual_seed(1337)
    rng = np.random.default_rng(2026)
    env = E2Ev3VectorEnv(n_envs=2, seed=4242, ascension=10, auto_reset=True, emit_priv=True, character="silent")
    model = E2Ev3EntityTransformer(E2Ev3ModelConfig.from_preset("v3_d256")).eval()

    # Advance env 0 into a real Silent combat state with >=2 legal actions (cards in hand + enemies)
    obs = env.obs_dict()
    for _ in range(80):
        if int(obs["is_macro"][0].item()) == 0 and int(obs["cand_mask"][0].sum().item()) >= 3:
            break
        obs, _ = env.step(_pick_legal(obs["cand_mask"], rng))
    assert int(obs["is_macro"][0].item()) == 0, "Failed to reach Silent combat state"
    assert float(obs["globals"][0, 79].item()) == 1.0, "Must be Silent character state"

    def _fwd(o: dict[str, torch.Tensor], has_priv_val: float):
        hp = torch.full((o["globals"].shape[0],), has_priv_val, dtype=torch.float32)
        with torch.no_grad():
            return model(
                o["globals"], o["relics"],
                o["act_types"], o["act_eids"], o["act_feats"],
                o["deck_eids"], o["deck_counts"], o["deck_meta"], o["relic_eids"],
                o["p_pwr_ids"], o["p_pwr_amts"], o["e_pwr_tok"], o["e_pwr_ids"], o["e_pwr_amts"],
                o["cand_mask"], o["cand_src"], o["cand_dst"], o["cand_sem"], o["cand_feats"],
                o["is_macro"],
                o["priv_globals"], o["priv_tok_types"], o["priv_tok_eids"], o["priv_tok_feats"],
                hp,
            )

    def _cand_key(o: dict[str, torch.Tensor], b: int, c: int) -> tuple:
        sem = int(o["cand_sem"][b, c].item())
        src = int(o["cand_src"][b, c].item())
        dst = int(o["cand_dst"][b, c].item())
        se = int(o["act_eids"][b, src - 7].item()) if src >= 7 else -src
        de = int(o["act_eids"][b, dst - 7].item()) if dst >= 7 else -dst
        cf = tuple(round(float(x), 4) for x in o["cand_feats"][b, c].tolist())
        return (sem, se, de, cf)

    def _check_equiv(label: str, o1: dict[str, torch.Tensor], o2: dict[str, torch.Tensor]) -> None:
        l1, vw1, vm1, vc1, hp1 = _fwd(o1, 0.0)
        l2, vw2, vm2, vc2, hp2 = _fwd(o2, 0.0)
        l1_p, *_ = _fwd(o1, 1.0)
        assert float((l1 - l1_p).abs().max().item()) == 0.0, f"{label}: policy leaked priv!"
        dv = max(
            float((vw1[0] - vw2[0]).abs().item()),
            float((vm1[0] - vm2[0]).abs().max().item()),
            float((vc1[0] - vc2[0]).abs().max().item()),
            float((hp1[0] - hp2[0]).abs().item()),
        )
        assert dv < 1e-5, f"{label}: Silent value NOT invariant (dv={dv:.2e})"
        m1 = o1["cand_mask"][0].nonzero(as_tuple=False).squeeze(-1).tolist()
        m2 = o2["cand_mask"][0].nonzero(as_tuple=False).squeeze(-1).tolist()
        map1: dict[tuple, list[float]] = {}
        map2: dict[tuple, list[float]] = {}
        for c in m1:
            map1.setdefault(_cand_key(o1, 0, c), []).append(float(l1[0, c].item()))
        for c in m2:
            map2.setdefault(_cand_key(o2, 0, c), []).append(float(l2[0, c].item()))
        assert set(map1.keys()) == set(map2.keys()), f"{label}: Silent candidate keys differ!"
        max_dl = max(abs(a - b) for k in map1 for a, b in zip(sorted(map1[k]), sorted(map2[k])))
        assert max_dl < 1e-5, f"{label}: Silent logits NOT equivariant (max_dl={max_dl:.2e})"

    base_obs = {k: v.clone() for k, v in env.refresh_obs().items()}
    env.lib.e2e_v3_test_reverse_hand(env._vec, 0)
    rev_hand = {k: v.clone() for k, v in env.refresh_obs().items()}
    _check_equiv("Silent Hand Reversal", base_obs, rev_hand)

    env.lib.e2e_v3_test_reverse_enemies(env._vec, 0)
    rev_en = {k: v.clone() for k, v in env.refresh_obs().items()}
    _check_equiv("Silent Enemy Reversal", rev_hand, rev_en)

    env.lib.e2e_v3_test_reverse_powers(env._vec, 0)
    rev_pwr = {k: v.clone() for k, v in env.refresh_obs().items()}
    _check_equiv("Silent PowerMap Reversal", rev_en, rev_pwr)

    env.lib.e2e_v3_test_reverse_relics_and_shuffle_piles(env._vec, 0, 98765)
    shuf_obs = {k: v.clone() for k, v in env.refresh_obs().items()}
    _check_equiv("Silent Relic+3-Pile Shuffle (No-S/L)", rev_pwr, shuf_obs)
    env.close()
    print("   -> PASS! Silent Hand/Enemy/PowerMap/Relic+Pile equivariance (<1e-5) & 0.0 priv leak verified.")


def test_7_distill_cli_silent() -> None:
    print("[7/8] End-to-end MCTS Self-Distillation CLI smoke test (--character silent)...")
    torch.manual_seed(11)
    cfg = E2Ev3ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_sem=16, use_aux_hp=True)
    model = E2Ev3EntityTransformer(cfg)
    with tempfile.TemporaryDirectory() as td:
        init_ckpt = Path(td) / "init.pt"
        save_dir = Path(td) / "distill"
        torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(cfg)}, init_ckpt)
        env_vars = os.environ.copy()
        env_vars["PYTHONPATH"] = str(ROOT / "python")
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable, "-m", "sts2.train.distill",
            "--init-ckpt", str(init_ckpt),
            "--save-dir", str(save_dir),
            "--character", "silent",
            "--n-envs", "2",
            "--rollout-steps", "8",
            "--total-updates", "1",
            "--microbatch-size", "8",
            "--eff-batch", "16",
            "--ppo-epochs", "1",
            "--n-worlds", "1",
            "--sims-per-world", "4",
            "--eval-every-updates", "1",
            "--eval-episodes", "2",
            "--eval-envs", "2",
        ]
        proc = subprocess.run(cmd, env=env_vars, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, f"Silent distill CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert (save_dir / "metrics.jsonl").exists(), "Distill metrics.jsonl missing"
        saved = torch.load(save_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert saved.get("character") == "silent", f"Expected character='silent' in latest.pt, got {saved.get('character')!r}"
        # Verify cross-character mismatch fails loudly
        bad_cmd = [
            sys.executable, "-m", "sts2.train.distill",
            "--init-ckpt", str(save_dir / "latest.pt"),
            "--save-dir", str(Path(td) / "distill_bad"),
            "--character", "ironclad",
            "--n-envs", "2", "--rollout-steps", "4", "--total-updates", "1",
        ]
        bad_proc = subprocess.run(bad_cmd, env=env_vars, capture_output=True, text=True, timeout=60)
        assert bad_proc.returncode != 0 and "Character mismatch" in bad_proc.stderr, (
            f"Expected ValueError on cross-character init-ckpt, got rc={bad_proc.returncode}\nSTDERR:\n{bad_proc.stderr}"
        )
    print("   -> PASS! Silent MCTS Distill CLI completed 1 full update + eval + character-tag guard cleanly.")


def test_8_native_infer_silent() -> None:
    print("[8/8] Native C++20 inference (libsts2_infer.so) FP32 & INT8 parity on Silent obs...")
    torch.manual_seed(2025)
    cfg = E2Ev3ModelConfig.from_preset("tiny")
    model = E2Ev3EntityTransformer(cfg).eval()
    env = E2Ev3VectorEnv(n_envs=8, seed=909, ascension=10, emit_priv=False, character="silent")
    rng = np.random.default_rng(77)
    obs = env.refresh_obs()
    for _ in range(15):
        obs, _ = env.step(_pick_legal(obs["cand_mask"], rng))

    with torch.no_grad():
        lg_t, vw_l, vm_l, vc_l, _ = model(
            obs["globals"], obs["relics"],
            obs["act_types"], obs["act_eids"], obs["act_feats"],
            obs["deck_eids"], obs["deck_counts"], obs["deck_meta"], obs["relic_eids"],
            obs["p_pwr_ids"], obs["p_pwr_amts"], obs["e_pwr_tok"], obs["e_pwr_ids"], obs["e_pwr_amts"],
            obs["cand_mask"], obs["cand_src"], obs["cand_dst"], obs["cand_sem"], obs["cand_feats"],
            obs["is_macro"],
        )
        vw_t = torch.sigmoid(vw_l).numpy()
        vm_t = (torch.softmax(vm_l, dim=-1) * model.mile_support).sum(dim=-1).numpy()
        vc_t = (torch.softmax(vc_l, dim=-1) * model.combat_support).sum(dim=-1).numpy()
        lg_np = lg_t.numpy()

    lib = ctypes.CDLL(str(ROOT / "build" / "libsts2_infer.so"))
    vp, cp, i32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32
    i32_p, i16_p, u8_p, f32_p = (
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
    )
    lib.sts2_net_load.argtypes = [cp, i32]; lib.sts2_net_load.restype = vp
    lib.sts2_net_destroy.argtypes = [vp]; lib.sts2_net_destroy.restype = None
    lib.sts2_net_predict_batch.argtypes = [
        vp, i32, f32_p, f32_p, i32_p, i32_p, f32_p, i32_p, u8_p, u8_p, i32_p,
        i16_p, i16_p, u8_p, i16_p, i16_p, u8_p, i16_p, i16_p, i16_p, f32_p, u8_p,
        f32_p, f32_p, f32_p, f32_p, i32,
    ]
    lib.sts2_net_predict_batch.restype = None

    def _ptr(t: torch.Tensor, ct):
        return t.contiguous().numpy().ctypes.data_as(ctypes.POINTER(ct))

    mask = obs["cand_mask"].numpy().astype(bool)
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "silent_tiny.pt"
        bin_p = Path(td) / "silent_tiny.bin"
        torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(cfg)}, ckpt_p)
        export_e2e_v3_bin(str(ckpt_p), str(bin_p))
        for use_i8, tol in ((0, 1e-5), (1, 2e-3)):
            h = lib.sts2_net_load(str(bin_p).encode(), use_i8)
            assert h, f"sts2_net_load failed for use_i8={use_i8}"
            B, M = obs["globals"].shape[0], obs["cand_mask"].shape[1]
            o_lg = np.zeros((B, M), dtype=np.float32)
            o_vw = np.zeros((B,), dtype=np.float32)
            o_vm = np.zeros((B,), dtype=np.float32)
            o_vc = np.zeros((B,), dtype=np.float32)
            lib.sts2_net_predict_batch(
                h, B,
                _ptr(obs["globals"], ctypes.c_float), _ptr(obs["relics"], ctypes.c_float),
                _ptr(obs["act_types"], ctypes.c_int32), _ptr(obs["act_eids"], ctypes.c_int32),
                _ptr(obs["act_feats"], ctypes.c_float), _ptr(obs["deck_eids"], ctypes.c_int32),
                _ptr(obs["deck_counts"], ctypes.c_uint8), _ptr(obs["deck_meta"], ctypes.c_uint8),
                _ptr(obs["relic_eids"], ctypes.c_int32),
                _ptr(obs["p_pwr_ids"], ctypes.c_int16), _ptr(obs["p_pwr_amts"], ctypes.c_int16),
                _ptr(obs["e_pwr_tok"], ctypes.c_uint8), _ptr(obs["e_pwr_ids"], ctypes.c_int16),
                _ptr(obs["e_pwr_amts"], ctypes.c_int16),
                _ptr(obs["cand_mask"], ctypes.c_uint8), _ptr(obs["cand_src"], ctypes.c_int16),
                _ptr(obs["cand_dst"], ctypes.c_int16), _ptr(obs["cand_sem"], ctypes.c_int16),
                _ptr(obs["cand_feats"], ctypes.c_float), _ptr(obs["is_macro"], ctypes.c_uint8),
                o_lg.ctypes.data_as(f32_p), o_vw.ctypes.data_as(f32_p),
                o_vm.ctypes.data_as(f32_p), o_vc.ctypes.data_as(f32_p), 0,
            )
            lib.sts2_net_destroy(h)
            dl = float(np.max(np.abs(o_lg[mask] - lg_np[mask])))
            dv = max(float(np.max(np.abs(o_vw - vw_t))), float(np.max(np.abs(o_vm - vm_t))), float(np.max(np.abs(o_vc - vc_t))))
            assert dl < tol and dv < tol, f"Silent native infer use_i8={use_i8} diff too large: dl={dl:.2e} dv={dv:.2e}"
    env.close()
    print("   -> PASS! Silent native C++20 FP32 (<1e-5) & INT8 (<2e-3) parity verified.")


def main() -> None:
    test_1_vec_env_silent_and_mixed()
    test_2_model_forward_backward_silent()
    test_3_deterministic_eval_silent()
    test_4_search_eval_silent()
    test_5_ppo_train_cli_silent()
    test_6_silent_permutation_equivariance_and_nosl()
    test_7_distill_cli_silent()
    test_8_native_infer_silent()
    print("\n============================================================")
    print("ALL 8 SILENT E2E PYTHON INTEGRATION TESTS PASSED!")
    print("============================================================")


if __name__ == "__main__":
    main()
