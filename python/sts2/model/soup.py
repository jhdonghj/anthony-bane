#!/usr/bin/env python3
"""
Multi-Seed Validation & Greedy Model Soup (SWA) for STS2 E2E v3.1 checkpoints.

Evaluates candidate `.pt` checkpoints across multiple unseen seeds using 0-ply
deterministic evaluation (`run_deterministic_eval_v3`), ranks them by multi-seed
mean win rate, and greedily averages `ema_model` weights whenever adding a
candidate strictly improves the multi-seed mean win rate (with zero inference
latency overhead and zero `.bin` format changes).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from sts2.env.vec_env import CHARACTER_MODE_MAP, E2Ev3VectorEnv
from sts2.eval.deterministic import run_deterministic_eval_v3
from sts2.model.transformer import E2Ev3EntityTransformer, E2Ev3ModelConfig
from sts2.train.dist_utils import atomic_torch_save, strip_state_dict_prefix


def _load_ema_sd(path: Path) -> tuple[dict, E2Ev3ModelConfig]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    cfg_d = raw.get("cfg") or raw.get("model_cfg") or {}
    cfg = E2Ev3ModelConfig(**cfg_d)
    wkey = "ema_model" if isinstance(raw.get("ema_model"), dict) else "model"
    return strip_state_dict_prefix(raw[wkey]), cfg


def _average_state_dicts(sds: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    k = float(len(sds))
    out: dict[str, torch.Tensor] = {}
    for key, t0 in sds[0].items():
        if t0.is_floating_point():
            acc = t0.float().clone()
            for sd in sds[1:]:
                acc.add_(sd[key].float())
            out[key] = (acc / k).to(dtype=t0.dtype)
        else:
            out[key] = t0.clone()
    return out


def _eval_multiseed(
    model: E2Ev3EntityTransformer,
    eval_env: E2Ev3VectorEnv,
    seeds: list[int],
    episodes_per_seed: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[float, float, list[float]]:
    wrs: list[float] = []
    floors: list[float] = []
    for sd in seeds:
        res = run_deterministic_eval_v3(
            model=model,
            mile_support=model.mile_support,
            combat_support=model.combat_support,
            eval_env=eval_env,
            target_episodes_global=episodes_per_seed,
            eval_seed=sd,
            rank=0,
            world=1,
            device=device,
            amp_dtype=amp_dtype,
        )
        wrs.append(float(res["eval_wr"]))
        floors.append(float(res["eval_avg_floor"]))
    return sum(wrs) / len(wrs), sum(floors) / len(floors), wrs


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Seed Greedy Model Soup for STS2 v0.114.0")
    ap.add_argument("--ckpts", nargs="+", required=True, help="Candidate checkpoint paths (.pt)")
    ap.add_argument("--character", choices=sorted(CHARACTER_MODE_MAP), default="regent")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--seeds", type=str, default="1100001,1100002,1100003")
    ap.add_argument("--episodes", type=int, default=256, help="Episodes evaluated per seed")
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--out", type=str, default="checkpoints/regent_soup.pt")
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    ckpt_paths = [Path(p) for p in args.ckpts]
    sds: list[dict[str, torch.Tensor]] = []
    cfg: E2Ev3ModelConfig | None = None
    for p in ckpt_paths:
        sd, c = _load_ema_sd(p)
        sds.append(sd)
        if cfg is None:
            cfg = c
    assert cfg is not None

    model = E2Ev3EntityTransformer(cfg).to(device)
    eval_env = E2Ev3VectorEnv(
        n_envs=args.n_envs,
        ascension=args.ascension,
        emit_priv=False,
        seed=seeds[0],
        character=args.character,
    )
    eval_env.set_curriculum(warmup_inject_prob=0.0, combat_practice_prob=0.0, ascension=args.ascension)

    scored: list[tuple[float, float, int, Path, list[float]]] = []
    for idx, (p, sd) in enumerate(zip(ckpt_paths, sds)):
        model.load_state_dict(sd, strict=True)
        mean_wr, mean_fl, per_seed = _eval_multiseed(model, eval_env, seeds, args.episodes, device, amp_dtype)
        scored.append((mean_wr, mean_fl, idx, p, per_seed))
        print(
            f"[Soup Eval {idx+1}/{len(ckpt_paths)}] {p.name}: mean_WR={mean_wr*100:.2f}% "
            f"floor={mean_fl:.2f} seeds={[round(x*100, 2) for x in per_seed]}",
            flush=True,
        )

    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_wr, best_fl, best_idx, best_path, _ = scored[0]
    ingredients = [best_idx]
    print(f"[Soup Init] Best individual: {best_path.name} mean_WR={best_wr*100:.2f}%", flush=True)

    for _, _, cand_idx, cand_path, _ in scored[1:]:
        trial_ids = ingredients + [cand_idx]
        avg_sd = _average_state_dicts([sds[i] for i in trial_ids])
        model.load_state_dict(avg_sd, strict=True)
        trial_wr, trial_fl, per_seed = _eval_multiseed(model, eval_env, seeds, args.episodes, device, amp_dtype)
        if trial_wr > best_wr + 1e-6 or (abs(trial_wr - best_wr) <= 1e-6 and trial_fl > best_fl + 0.05):
            ingredients = trial_ids
            best_wr, best_fl = trial_wr, trial_fl
            print(
                f"[Soup ADD] +{cand_path.name} -> mean_WR={best_wr*100:.2f}% floor={best_fl:.2f} "
                f"(k={len(ingredients)})",
                flush=True,
            )
        else:
            print(
                f"[Soup SKIP] {cand_path.name} -> trial_WR={trial_wr*100:.2f}% <= best={best_wr*100:.2f}%",
                flush=True,
            )

    final_sd = sds[ingredients[0]] if len(ingredients) == 1 else _average_state_dicts([sds[i] for i in ingredients])
    out_path = Path(args.out)
    atomic_torch_save(
        {
            "version": "e2e_v3",
            "character": args.character,
            "cfg": cfg.__dict__,
            "model": final_sd,
            "ema_model": final_sd,
            "update": 0,
            "global_steps": 0,
            "best_eval_wr": float(best_wr),
            "soup_sources": [str(ckpt_paths[i]) for i in ingredients],
            "soup_seeds": seeds,
        },
        out_path,
    )
    print(
        f"[Soup DONE] Saved {out_path} from {len(ingredients)} ckpt(s): "
        f"{[ckpt_paths[i].name for i in ingredients]} | mean_WR={best_wr*100:.2f}%",
        flush=True,
    )
    eval_env.close()


if __name__ == "__main__":
    main()
