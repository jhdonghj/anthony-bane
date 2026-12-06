#!/usr/bin/env python3
"""End-to-end Python integration tests for The Regent (VectorEnv, Transformer, Eval, Search)."""
from __future__ import annotations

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
from sts2.model.transformer import E2Ev3ModelConfig, E2Ev3EntityTransformer, act_v3_from_tensors


def _pick_legal(cand_mask: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    m = cand_mask.numpy()
    acts = np.zeros(m.shape[0], dtype=np.int32)
    for i in range(m.shape[0]):
        idx = np.flatnonzero(m[i])
        assert len(idx) > 0, f"Env {i} has 0 legal actions!"
        acts[i] = int(rng.choice(idx))
    return torch.from_numpy(acts)


def test_1_vec_env_regent() -> None:
    print("[1/4] VectorEnv Regent character mode (rollouts + obs checks)...")
    rng = np.random.default_rng(2026)

    env = E2Ev3VectorEnv(n_envs=16, seed=777, ascension=10, auto_reset=True, emit_priv=True, character="regent")
    obs = env.obs_dict()
    assert torch.all(obs["globals"][:, 79] == 2.0), "Regent envs must set globals[:, 79] == 2.0"
    assert torch.allclose(obs["globals"][:, 23], torch.full((16,), 0.75), atol=1e-5), "Regent max_hp must be 75"
    assert torch.allclose(obs["globals"][:, 21], torch.full((16,), 0.60), atol=1e-5), "A10 Regent start hp must be 60"

    combats_seen = 0
    for _ in range(120):
        acts = _pick_legal(obs["cand_mask"], rng)
        obs, _ = env.step(acts)
        assert torch.isfinite(obs["globals"]).all(), "Non-finite globals in Regent rollout"
        assert torch.isfinite(obs["act_feats"]).all(), "Non-finite act_feats in Regent rollout"
        assert torch.isfinite(obs["cand_feats"]).all(), "Non-finite cand_feats in Regent rollout"
        assert torch.all(obs["globals"][:, 79] == 2.0), "Regent character flag must persist across resets"
        combats_seen += int((obs["is_macro"] == 0).sum().item())
    assert combats_seen > 50, f"Expected many Regent combat steps, got {combats_seen}"
    env.close()
    print(f"   -> PASS! Regent combats_seen={combats_seen}")


def test_2_model_forward_backward_regent() -> None:
    print("[2/4] Transformer forward/backward on Regent obs (Public & Priv Critic)...")
    torch.manual_seed(42)
    env = E2Ev3VectorEnv(n_envs=8, seed=101, ascension=10, auto_reset=True, emit_priv=True, character="regent")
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
    assert obs["cand_mask"][torch.arange(8), acts].all(), "Model chose illegal Regent action!"
    env.close()
    print("   -> PASS! Public + Priv forward/backward and legal greedy action verified.")


def test_3_deterministic_eval_regent() -> None:
    print("[3/4] Deterministic 0-ply evaluation harness on Regent...")
    torch.manual_seed(7)
    cfg = E2Ev3ModelConfig.from_preset("tiny")
    model = E2Ev3EntityTransformer(cfg)
    eval_env = E2Ev3VectorEnv(n_envs=4, seed=202, ascension=10, auto_reset=True, emit_priv=False, character="regent")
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
    print(f"   -> PASS! Regent 0-ply eval: eps={res['eval_episodes']}, avg_floor={res['eval_avg_floor']:.2f}")


def test_4_search_eval_regent() -> None:
    print("[4/4] Batched IS-MCTS SearchEvaluatorV3 on Regent...")
    torch.manual_seed(9)
    cfg = E2Ev3ModelConfig.from_preset("tiny")
    model = E2Ev3EntityTransformer(cfg)
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "tiny_regent.pt"
        torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "ema_model": model.state_dict()}, ckpt_path)
        ev = SearchEvaluatorV3(ckpt_path=str(ckpt_path), device=torch.device("cpu"), use_ema=False, use_bf16=False)
        spec = SearchSpecV3(
            name="RegentSearchSmoke",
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
            character="regent",
        )
    assert res["n_eps"] == 4 and res["searched_decisions"] > 0, f"Expected Regent search decisions, got {res}"
    print(
        f"   -> PASS! Regent Search Eval: eps={res['n_eps']}, searched={res['searched_decisions']}, "
        f"lethal={res['lethal_hits']}, tt={res['tt_hits']}/{res['tt_lookups']}"
    )


if __name__ == "__main__":
    test_1_vec_env_regent()
    test_2_model_forward_backward_regent()
    test_3_deterministic_eval_regent()
    test_4_search_eval_regent()
    print("\nALL REGENT PYTHON E2E TESTS PASSED!")
