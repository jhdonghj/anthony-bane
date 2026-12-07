#!/usr/bin/env python3
"""
Parallel Multi-GPU MCTS + Hybrid Rule Inference Ablation for E2E v3.1 (Strict No-S/L).

Runs a single named arm (or all arms) on 1,024 unseen A10 seeds (`1100001,2100001`),
sharded cleanly across 8 local GPUs (via multiprocessing) for ~90s per arm!
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from sts2.eval.search_eval import SearchEvaluatorV3, SearchSpecV3


def build_arms() -> dict[str, SearchSpecV3]:
    return {
        "G0": SearchSpecV3(name="G0_greedy", trigger="none", n_worlds=0, sims_per_world=0),
        "L0_lethal": SearchSpecV3(
            name="L0_lethal_only", trigger="none", n_worlds=0, sims_per_world=0,
            use_lethal=1, lethal_max_nodes=384,
        ),
        "L4_sel2": SearchSpecV3(
            name="L4_sel2",
            trigger="sel_tiered", p_thresh=0.80, elite_p_thresh=0.90, boss_p_cap=0.995,
            n_worlds=8, sims_per_world=16, leaf_value="v_combat", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=2, select_param=0.005,
            use_tt=1, use_lethal=1, use_loop_ff=1, lethal_max_nodes=384,
        ),
        "L4_vwin": SearchSpecV3(
            name="L4_sel2_vwin",
            trigger="sel_tiered", p_thresh=0.80, elite_p_thresh=0.90, boss_p_cap=0.995,
            n_worlds=8, sims_per_world=16, leaf_value="v_win", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=2, select_param=0.005,
            use_tt=1, use_lethal=1, use_loop_ff=1, lethal_max_nodes=384,
        ),
        "L4_vwin_noleth": SearchSpecV3(
            name="L4_sel2_vwin_noleth",
            trigger="sel_tiered", p_thresh=0.80, elite_p_thresh=0.90, boss_p_cap=0.995,
            n_worlds=8, sims_per_world=16, leaf_value="v_win", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=2, select_param=0.005,
            use_tt=1, use_lethal=0, use_loop_ff=1,
        ),
        "L4_sel2_noleth": SearchSpecV3(
            name="L4_sel2_noleth",
            trigger="sel_tiered", p_thresh=0.80, elite_p_thresh=0.90, boss_p_cap=0.995,
            n_worlds=8, sims_per_world=16, leaf_value="v_combat", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=2, select_param=0.005,
            use_tt=1, use_lethal=0, use_loop_ff=1,
        ),
        "L4_sel5": SearchSpecV3(
            name="L4_sel5",
            trigger="sel_tiered", p_thresh=0.80, elite_p_thresh=0.90, boss_p_cap=0.995,
            n_worlds=8, sims_per_world=16, leaf_value="v_combat", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=5, select_param=0.004,
            use_tt=1, use_lethal=1, use_loop_ff=1, lethal_max_nodes=384,
        ),
        "L4_hptb015": SearchSpecV3(
            name="L4_sel2_hptb015",
            trigger="sel_tiered", p_thresh=0.80, elite_p_thresh=0.90, boss_p_cap=0.995,
            n_worlds=8, sims_per_world=16, leaf_value="v_combat", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=2, select_param=0.005,
            use_tt=1, use_lethal=1, use_loop_ff=1, lethal_max_nodes=384,
            hp_tb_band=0.015, hp_tb_margin=0.015, hp_tb_min_v=0.60,
        ),
        "L4_hptb025": SearchSpecV3(
            name="L4_sel2_hptb025",
            trigger="sel_tiered", p_thresh=0.80, elite_p_thresh=0.90, boss_p_cap=0.995,
            n_worlds=8, sims_per_world=16, leaf_value="v_combat", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=2, select_param=0.005,
            use_tt=1, use_lethal=1, use_loop_ff=1, lethal_max_nodes=384,
            hp_tb_band=0.015, hp_tb_margin=0.025, hp_tb_min_v=0.60,
        ),
        "L4_deep": SearchSpecV3(
            name="L4_deep_W12K24",
            trigger="sel_tiered", p_thresh=0.85, elite_p_thresh=0.95, boss_p_cap=0.998,
            n_worlds=12, sims_per_world=24, leaf_value="v_combat", leaf_priv=1,
            c_puct=1.0, fpu_reduction=0.15, fpu_root_reduction=0.20,
            q_scale_floor=0.05, use_q_norm=1, prior_temp=1.25, gamma_turn=0.9995,
            select_mode=2, select_param=0.005,
            use_tt=1, use_lethal=1, use_loop_ff=1, lethal_max_nodes=384,
        ),
    }


def _worker(
    gpu_id: int,
    ckpt: str,
    spec: SearchSpecV3,
    seeds: list[int],
    eps_per_seed: int,
    n_envs: int,
    ascension: int,
    character: str,
    out_q: Any,
) -> None:
    import torch
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    ev = SearchEvaluatorV3(ckpt_path=ckpt, device=dev, use_ema=True, use_bf16=(dev.type == "cuda"))
    res = ev.run_multi_seed(
        spec=spec, seeds=seeds, eps_per_seed=eps_per_seed, n_envs=n_envs, ascension=ascension, character=character,
    )
    out_q.put((gpu_id, res))


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    z = (abs(b - c) - 1.0) / math.sqrt(n) if abs(b - c) >= 1 else 0.0
    return math.erfc(z / math.sqrt(2.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--arms", type=str, default="G0,L0_lethal,L4_vwin_noleth")
    ap.add_argument("--base-seeds", type=str, default="1100001,2100001")
    ap.add_argument("--eps-per-seed", type=int, default=512)
    ap.add_argument("--n-gpus", type=int, default=1)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--character", type=str, default="ironclad", choices=["ironclad", "silent", "mixed", "fool", "necrobinder", "regent", "defect", "mixed_all"])
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    # Fail fast before spawning GPU workers if checkpoint character tag disagrees with --character!
    import torch
    from sts2.env.vec_env import validate_ckpt_character
    raw_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    validate_ckpt_character(raw_meta, args.character, ckpt_label=args.ckpt, allow_subset=True)
    del raw_meta

    all_arms = build_arms()
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    base_seeds = [int(s.strip()) for s in args.base_seeds.split(",") if s.strip()]
    n_gpus = max(1, args.n_gpus)

    # Shard waves deterministically across n_gpus: each GPU runs eps_per_seed // n_gpus per base_seed
    # using distinct seed offsets so all 1,024 episodes are paired identically across every arm!
    assert args.eps_per_seed % n_gpus == 0
    eps_per_gpu_seed = args.eps_per_seed // n_gpus
    shard_seeds: list[list[int]] = []
    for g in range(n_gpus):
        shard_seeds.append([bs + g * 10007 for bs in base_seeds])

    ctx = mp.get_context("spawn")
    summary: dict[str, Any] = {"ckpt": args.ckpt, "base_seeds": base_seeds, "eps_per_seed": args.eps_per_seed, "arms": {}}
    baseline_wins_vec: list[int] | None = None

    for aname in arm_names:
        spec = all_arms[aname]
        t0 = time.perf_counter()
        q = ctx.Queue()
        procs = []
        for g in range(n_gpus):
            p = ctx.Process(
                target=_worker,
                args=(g, args.ckpt, spec, shard_seeds[g], eps_per_gpu_seed, min(args.n_envs, eps_per_gpu_seed), args.ascension, args.character, q),
            )
            p.start()
            procs.append(p)
        parts = [q.get() for _ in range(n_gpus)]
        for p in procs:
            p.join()
        parts.sort(key=lambda x: x[0])
        dt = time.perf_counter() - t0

        # Merge exact episode vectors in deterministic GPU order
        won_vec: list[int] = []
        act_vec: list[int] = []
        fl_vec: list[int] = []
        hp_wins: list[int] = []
        boss4: dict[str, int] = {"QUEEN": 0, "AEONGLASS": 0, "THE_KIN": 0, "TEST_SUBJECT": 0}
        deaths: dict[str, int] = {}
        tot_dec = tot_cbt = tot_nt = tot_srch = tot_flip = tot_lethal = tot_hptb = 0

        for _, r in parts:
            won_vec.extend(r["episode_won"])
            act_vec.extend(r["episode_act"])
            fl_vec.extend(r["episode_floor"])
            for w, hp in zip(r["episode_won"], r["episode_end_hp"]):
                if w:
                    hp_wins.append(int(hp))
            diag = r.get("diagnostics", {})
            for bk, bv in diag.get("boss4_deaths", {}).items():
                boss4[bk] = boss4.get(bk, 0) + int(bv)
            for ek, ev_cnt in diag.get("death_top_encounters", []):
                deaths[ek] = deaths.get(ek, 0) + int(ev_cnt)
            tot_dec += int(r.get("total_decisions", 0))
            tot_cbt += int(r.get("combat_decisions", 0))
            tot_nt += int(r.get("nontrivial_combat_decisions", 0))
            tot_srch += int(r.get("searched_decisions", 0))
            tot_flip += int(r.get("flipped_decisions", 0))
            tot_lethal += int(r.get("lethal_hits", 0))
            tot_hptb += int(r.get("hp_tiebreak_flips", 0))

        n = len(won_vec)
        wins = sum(won_vec)
        wr = wins / max(1, n)
        a1 = sum(1 for a in act_vec if a >= 2) / max(1, n)
        a2 = sum(1 for a in act_vec if a >= 3) / max(1, n)
        avg_fl = sum(fl_vec) / max(1, n)
        avg_hp_win = sum(hp_wins) / max(1, len(hp_wins))

        paired = {}
        if baseline_wins_vec is None:
            baseline_wins_vec = won_vec
        else:
            gain = sum(1 for a, b in zip(baseline_wins_vec, won_vec) if a == 0 and b == 1)
            loss = sum(1 for a, b in zip(baseline_wins_vec, won_vec) if a == 1 and b == 0)
            paired = {"gain": gain, "loss": loss, "net": gain - loss, "mcnemar_p": round(mcnemar_p(gain, loss), 6)}

        arm_rec = {
            "episodes": n,
            "wins": wins,
            "wr": round(wr * 100.0, 3),
            "act1": round(a1 * 100.0, 2),
            "act2": round(a2 * 100.0, 2),
            "avg_floor": round(avg_fl, 3),
            "avg_end_hp_win": round(avg_hp_win, 2),
            "boss4_deaths": boss4,
            "boss4_total": sum(boss4.values()),
            "top_deaths": sorted(deaths.items(), key=lambda x: -x[1])[:12],
            "searched_pct": round(100.0 * tot_srch / max(1, tot_nt), 2),
            "flipped_pct": round(100.0 * tot_flip / max(1, tot_srch), 2),
            "lethal_pct": round(100.0 * tot_lethal / max(1, tot_nt), 2),
            "hp_tb_flips": tot_hptb,
            "paired_vs_first": paired,
            "elapsed_sec": round(dt, 1),
            "ep_won": won_vec,
        }
        summary["arms"][aname] = arm_rec
        p_str = f" | vs_G0=+{paired['gain']}/-{paired['loss']} (net={paired['net']:+d}, p={paired['mcnemar_p']:.5f})" if paired else ""
        print(
            f"[{aname:11s}] WR={arm_rec['wr']:6.2f}% ({wins}/{n}) | A1={arm_rec['act1']:5.1f}% A2={arm_rec['act2']:5.1f}% "
            f"F={arm_rec['avg_floor']:5.2f} EndHP={arm_rec['avg_end_hp_win']:5.1f} 4Boss={arm_rec['boss4_total']:3d} "
            f"| srch={arm_rec['searched_pct']:4.1f}% leth={arm_rec['lethal_pct']:4.1f}% hpTB={tot_hptb}{p_str} ({dt:.1f}s)",
            flush=True,
        )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))

    print(f"\nSaved ablation results -> {args.out}")


if __name__ == "__main__":
    main()
