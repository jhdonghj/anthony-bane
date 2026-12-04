import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sts2.env.vec_env import E2Ev3VectorEnv
from sts2.eval.deterministic import run_deterministic_eval_v3
from sts2.model.transformer import (
    E2Ev3EntityTransformer,
    E2Ev3ModelConfig,
    strip_state_dict_prefix as _strip_prefix,
)
from sts2.train.dist_utils import init_distributed


def wilson_ci95(wins: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    rank, world, local_rank, device = init_distributed()
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    seeds = [1100001, 2100001, 3100001, 4100001]
    eps_per_seed = 1024  # 4,096 strictly unseen seeds per ckpt

    base = Path("/mnt/vepfs/base2/wangzeyuan/sts2_sim/logs/e2e_v31_fool_d384_wsd12b_32gpu")
    specs = [
        ("1. Pre-Cooldown 9.96B (u19k, EMA)", base / "ckpt_upd019000.pt", "ema_model"),
        ("2. Cooldown 10.49B (u20k, EMA)",    base / "ckpt_upd020000.pt", "ema_model"),
        ("3. Cooldown 11.01B (u21k, EMA)",    base / "ckpt_upd021000.pt", "ema_model"),
        ("4. Cooldown 11.53B (u22k, EMA)",    base / "ckpt_upd022000.pt", "ema_model"),
        ("5. Cooldown best.pt (EMA)",         base / "best.pt",           "ema_model"),
        ("6. Final 12.0B (latest, EMA)",      base / "latest.pt",         "ema_model"),
        ("7. Final 12.0B (latest, RAW)",      base / "latest.pt",         "model"),
    ]
    specs = [(l, p, k) for (l, p, k) in specs if p.is_file()]

    eval_env = E2Ev3VectorEnv(
        n_envs=32,
        seed=seeds[0] + rank * 1009,
        ascension=10,
        auto_reset=False,
        emit_priv=False,
        character="fool",
    )

    raw0 = torch.load(specs[0][1], map_location="cpu", weights_only=False)
    cfg = E2Ev3ModelConfig(**(raw0.get("cfg") or raw0.get("model_cfg") or {}))
    model = E2Ev3EntityTransformer(cfg).to(device).eval()

    results = []
    for label, path, pref_key in specs:
        t0 = time.perf_counter()
        raw = torch.load(path, map_location="cpu", weights_only=False)
        wkey = pref_key if (pref_key in raw and isinstance(raw[pref_key], dict)) else "model"
        model.load_state_dict(_strip_prefix(raw[wkey]), strict=True)
        model.eval()

        w_sum = a1_sum = a2_sum = fl_sum = 0.0
        n_tot = 0
        per_seed = {}
        for sd_base in seeds:
            m = run_deterministic_eval_v3(
                model=model,
                mile_support=model.mile_support,
                combat_support=model.combat_support,
                eval_env=eval_env,
                target_episodes_global=eps_per_seed,
                eval_seed=sd_base,
                rank=rank,
                world=world,
                device=device,
                amp_dtype=amp_dtype,
            )
            eps_n = int(round(m.get("eval_episodes", eps_per_seed)))
            w_sum += m["eval_wr"] * eps_n
            a1_sum += m["eval_act1_pass"] * eps_n
            a2_sum += m["eval_act2_pass"] * eps_n
            fl_sum += m["eval_avg_floor"] * eps_n
            n_tot += eps_n
            per_seed[str(sd_base)] = round(m["eval_wr"] * 100.0, 2)

        wr = w_sum / max(1, n_tot)
        lo, hi = wilson_ci95(int(round(w_sum)), n_tot)
        dt = time.perf_counter() - t0
        rec = {
            "label": label,
            "ckpt": str(path),
            "weights": wkey,
            "update": int(raw.get("update", -1)),
            "global_steps": int(raw.get("global_steps", -1)),
            "episodes": n_tot,
            "wins": int(round(w_sum)),
            "wr": round(wr * 100.0, 3),
            "ci95": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
            "act1": round(a1_sum / n_tot * 100.0, 2),
            "act2": round(a2_sum / n_tot * 100.0, 2),
            "act3_cond": round((w_sum / max(1e-9, a2_sum)) * 100.0, 2),
            "avg_floor": round(fl_sum / n_tot, 3),
            "per_seed": per_seed,
            "sec": round(dt, 1),
        }
        results.append(rec)
        if rank == 0:
            print(
                f"{label:36s} [{wkey:9s}] u={rec['update']:5d} | WR={rec['wr']:6.2f}% [{lo*100:.2f}%, {hi*100:.2f}%] | "
                f"A1={rec['act1']:5.2f}% A2={rec['act2']:5.2f}% A3|2={rec['act3_cond']:5.2f}% fl={rec['avg_floor']:5.2f} | "
                f"seeds={per_seed} ({dt:.1f}s)",
                flush=True,
            )

    eval_env.close()
    if rank == 0:
        out_p = base / "unbiased_eval_4096.json"
        out_p.write_text(json.dumps(results, indent=2))
        print(f"SAVED -> {out_p}", flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
