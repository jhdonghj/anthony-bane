#!/usr/bin/env python3
"""Weights & Biases metric logger & live JSONL tailer for STS2 v3 training runs."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]


def _normalize_proxy(proxy: str | None) -> str:
    p = (proxy or "").strip()
    if p and "://" not in p:
        p = f"http://{p}"
    return p


def load_wandb_defaults(secret_path: Path | None = None) -> dict[str, str]:
    sec_p = secret_path or (ROOT / "logs" / ".wandb_secret.json")
    data: dict[str, str] = {}
    if sec_p.exists():
        try:
            raw = json.loads(sec_p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = {str(k): str(v) for k, v in raw.items() if v is not None}
        except Exception:
            data = {}
    return data


def format_metrics_record(rec: dict[str, Any], step_offset: int = 0) -> dict[str, float | int] | None:
    rtype = rec.get("type")
    if rtype not in ("train", "eval"):
        return None
    gs = int(rec.get("global_steps", 0))
    upd = int(rec.get("update", 0))
    out: dict[str, float | int] = {
        "global_steps": gs,
        "update": upd,
        "total_pipeline_steps": int(step_offset) + gs,
    }

    def put(dst: str, src: str, scale: float = 1.0) -> None:
        v = rec.get(src)
        if v is not None:
            out[dst] = float(v) * scale if scale != 1.0 else (int(v) if isinstance(v, int) and not isinstance(v, bool) else float(v))

    if rtype == "train":
        put("train/win_rate", "train_wr")
        put("train/win_rate_pct", "train_wr", 100.0)
        put("train/avg_floor", "train_floor")
        put("train/avg_act", "train_act")
        put("train/lr", "lr")
        put("train/eff_global_batch", "eff_global_batch")
        put("train/alpha_mile", "alpha_mile")
        put("train/warmup_prob", "warmup_prob")

        put("entropy/combat", "ent_combat")
        put("entropy/macro", "ent_macro")
        put("entropy/coef_combat", "ent_c_coef")
        put("entropy/coef_macro", "ent_m_coef")

        put("loss/pg", "pg_loss")
        put("loss/vf_win_bce", "vf_bce")
        put("loss/vf_mile_ce", "vf_mile_ce")
        put("loss/vf_combat_ce", "vf_combat_ce")
        put("loss/aux_hp_bce", "aux_hp_bce")
        put("loss/distill_ce", "distill_ce")

        put("diagnostics/approx_kl", "approx_kl")
        put("diagnostics/clipfrac", "clipfrac")
        put("diagnostics/explained_var", "explained_var")
        put("diagnostics/ev_win", "ev_win")
        put("diagnostics/ev_mile", "ev_mile")
        put("diagnostics/lethal_found_frac", "lethal_found_frac")
        put("diagnostics/lethal_ovr_frac", "lethal_ovr_frac")
        put("diagnostics/expert_frac", "expert_frac")

        pwr = rec.get("pool_wr")
        if isinstance(pwr, list) and len(pwr) == 4:
            out["practice_pool/wr_act1_pct"] = float(pwr[0]) * 100.0
            out["practice_pool/wr_act2_elite_boss_pct"] = float(pwr[1]) * 100.0
            out["practice_pool/wr_act3_hall_elite_pct"] = float(pwr[2]) * 100.0
            out["practice_pool/wr_act3_double_boss_pct"] = float(pwr[3]) * 100.0

        put("perf/sps", "sps")
        put("perf/dt_roll", "dt_roll")
        put("perf/dt_opt", "dt_opt")
        put("perf/peak_vram_gb", "peak_vram_gb")
    else:
        put("eval/win_rate", "eval_wr")
        put("eval/win_rate_pct", "eval_wr", 100.0)
        put("eval/best_win_rate_pct", "best_eval_wr", 100.0)
        put("eval/act1_pass_pct", "eval_act1_pass", 100.0)
        put("eval/act2_pass_pct", "eval_act2_pass", 100.0)
        put("eval/act3_pass_pct", "eval_act3_pass", 100.0)
        put("eval/avg_floor", "eval_avg_floor")
        put("eval/eval_sec", "eval_sec")

    return out


class WandbMetricLogger:
    """Thin W&B wrapper using explicit proxy & gitignored API key fallback."""

    def __init__(
        self,
        *,
        entity: str = "",
        project: str = "SlayTheSpire2",
        run_name: str = "",
        run_id: str = "",
        proxy: str = "",
        step_offset: int = 0,
        config: dict[str, Any] | None = None,
    ) -> None:
        defaults = load_wandb_defaults()
        eff_entity = entity or defaults.get("entity", "2038855322-no")
        eff_project = project or defaults.get("project", "SlayTheSpire2")
        eff_proxy = _normalize_proxy(proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or defaults.get("proxy", ""))
        eff_key = os.environ.get("WANDB_API_KEY") or defaults.get("api_key", "")

        if eff_proxy:
            os.environ["HTTP_PROXY"] = eff_proxy
            os.environ["HTTPS_PROXY"] = eff_proxy
        if eff_key:
            os.environ["WANDB_API_KEY"] = eff_key

        import wandb  # noqa: PLC0415

        self._wandb = wandb
        self.step_offset = int(step_offset)
        log_root = ROOT / "logs"
        log_root.mkdir(parents=True, exist_ok=True)
        init_kwargs: dict[str, Any] = {
            "entity": eff_entity or None,
            "project": eff_project,
            "name": run_name or None,
            "id": run_id or None,
            "resume": "allow",
            "config": config or {},
            "dir": str(log_root),
        }
        self.run = wandb.init(**init_kwargs)
        wandb.define_metric("global_steps")
        wandb.define_metric("total_pipeline_steps")
        wandb.define_metric("*", step_metric="global_steps")

    @property
    def url(self) -> str:
        return str(getattr(self.run, "url", "") or "")

    def log_raw(self, rec: dict[str, Any]) -> bool:
        payload = format_metrics_record(rec, step_offset=self.step_offset)
        if payload is None:
            return False
        self.run.log(payload)
        return True

    def finish(self) -> None:
        self.run.finish()


def sync_log_dir(
    *,
    log_dir: Path,
    entity: str,
    project: str,
    run_name: str,
    run_id: str,
    proxy: str,
    step_offset: int,
    follow: bool,
    poll_sec: float = 2.0,
) -> None:
    metrics_path = log_dir / "metrics.jsonl"
    cfg_path = log_dir / "config.json"
    cursor_path = log_dir / ".wandb_cursor.json"

    while follow and not metrics_path.exists():
        time.sleep(poll_sec)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.jsonl in {log_dir}")

    cfg: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}

    eff_run_name = run_name or log_dir.name
    eff_run_id = run_id or eff_run_name.replace("_", "-")

    lines_synced = 0
    if cursor_path.exists():
        try:
            cur = json.loads(cursor_path.read_text(encoding="utf-8"))
            if cur.get("run_id") == eff_run_id and int(cur.get("step_offset", 0)) == int(step_offset):
                lines_synced = max(0, int(cur.get("lines_synced", 0)))
        except Exception:
            lines_synced = 0

    logger = WandbMetricLogger(
        entity=entity,
        project=project,
        run_name=eff_run_name,
        run_id=eff_run_id,
        proxy=proxy,
        step_offset=step_offset,
        config=cfg,
    )
    print(f"[wandb_sync] Connected: {logger.url} (cursor={lines_synced}, offset={step_offset})", flush=True)

    stop_req = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_req
        stop_req = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    try:
        while True:
            raw_lines = metrics_path.read_text(encoding="utf-8").splitlines()
            n_avail = len(raw_lines)
            if lines_synced > n_avail:
                lines_synced = 0
            logged_now = 0
            for idx in range(lines_synced, n_avail):
                line = raw_lines[idx].strip()
                if not line:
                    lines_synced = idx + 1
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # Wait for writer to flush partial trailing line
                    break
                logger.log_raw(rec)
                lines_synced = idx + 1
                logged_now += 1
            if logged_now > 0:
                tmp = cursor_path.with_suffix(".json.tmp")
                tmp.write_text(
                    json.dumps({"run_id": eff_run_id, "step_offset": step_offset, "lines_synced": lines_synced}, indent=2),
                    encoding="utf-8",
                )
                os.replace(tmp, cursor_path)
                print(f"[wandb_sync] Synced +{logged_now} records (total lines={lines_synced})", flush=True)

            if not follow or stop_req:
                break
            time.sleep(poll_sec)
    finally:
        logger.finish()
        print("[wandb_sync] Finished cleanly.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill & live-stream STS2 metrics.jsonl to Weights & Biases.")
    ap.add_argument("--log-dir", type=str, required=True)
    ap.add_argument("--entity", type=str, default="2038855322-no")
    ap.add_argument("--project", type=str, default="SlayTheSpire2")
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--run-id", type=str, default="")
    ap.add_argument("--proxy", type=str, default="http://127.0.0.1:7897")
    ap.add_argument("--step-offset", type=int, default=0)
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--poll-sec", type=float, default=2.0)
    args = ap.parse_args()

    sync_log_dir(
        log_dir=Path(args.log_dir),
        entity=args.entity,
        project=args.project,
        run_name=args.run_name,
        run_id=args.run_id,
        proxy=args.proxy,
        step_offset=args.step_offset,
        follow=args.follow,
        poll_sec=args.poll_sec,
    )


if __name__ == "__main__":
    main()
