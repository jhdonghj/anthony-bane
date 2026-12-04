"""Staged & plateau-triggered batch-size doubling and LR halving scheduler."""
from __future__ import annotations

import math
from typing import Any


class StagedPlateauScheduler:
    """
    Deterministic Staged or Automatic Plateau Batch-Doubling & LR-Halving Scheduler.
      - `staged`: exact step-milestone schedule (gold-standard for controlled multi-pod ablations!)
      - `plateau`: monitors eval_wr; after `plateau_patience` evals without >= `plateau_min_delta`
                   improvement (past `plateau_min_steps`), doubles batch until max then halves LR!
      - `cosine`: smooth cosine LR decay with constant base global batch.
      - `wsd`: staged milestones followed by smooth cosine cooldown over the final `cooldown_steps` to `min_lr`.
    """

    def __init__(
        self,
        mode: str,
        batch_stages: list[int],
        batch_milestones: list[int],
        lr_stages: list[float],
        lr_milestones: list[int],
        total_steps: int,
        lr_warmup_updates: int = 15,
        min_lr: float = 1e-5,
        plateau_patience: int = 6,
        plateau_min_delta: float = 0.005,
        plateau_min_steps: int = 500_000_000,
        cooldown_steps: int = 0,
    ) -> None:
        self.mode = mode.lower().strip()
        self.batch_stages = [int(x) for x in batch_stages]
        self.batch_milestones = [int(x) for x in batch_milestones]
        self.lr_stages = [float(x) for x in lr_stages]
        self.lr_milestones = [int(x) for x in lr_milestones]
        self.total_steps = max(1, int(total_steps))
        self.lr_warmup_updates = int(lr_warmup_updates)
        self.min_lr = float(min_lr)
        self.plateau_patience = max(1, int(plateau_patience))
        self.plateau_min_delta = float(plateau_min_delta)
        self.plateau_min_steps = int(plateau_min_steps)
        self.cooldown_steps = max(0, int(cooldown_steps))

        # Plateau runtime state (persisted cleanly in checkpoint!)
        self.batch_stage_idx = 0
        self.lr_stage_idx = 0
        self.plateau_best_wr = -1.0
        self.evals_no_improve = 0

    def get_batch_and_lr(self, upd: int, global_steps: int) -> tuple[int, float, int, int]:
        if self.mode == "staged":
            b_idx = 0
            for i, ms in enumerate(self.batch_milestones):
                if global_steps >= ms and i < len(self.batch_stages):
                    b_idx = i
            l_idx = 0
            for i, ms in enumerate(self.lr_milestones):
                if global_steps >= ms and i < len(self.lr_stages):
                    l_idx = i
            self.batch_stage_idx = b_idx
            self.lr_stage_idx = l_idx
            target_batch = self.batch_stages[b_idx]
            lr_now = self.lr_stages[l_idx]
        elif self.mode == "wsd":
            b_idx = 0
            for i, ms in enumerate(self.batch_milestones):
                if global_steps >= ms and i < len(self.batch_stages):
                    b_idx = i
            l_idx = 0
            for i, ms in enumerate(self.lr_milestones):
                if global_steps >= ms and i < len(self.lr_stages):
                    l_idx = i
            self.batch_stage_idx = b_idx
            self.lr_stage_idx = l_idx
            target_batch = self.batch_stages[b_idx]
            lr_now = self.lr_stages[l_idx]
            cd_start = max(0, self.total_steps - self.cooldown_steps)
            if self.cooldown_steps > 0 and global_steps >= cd_start:
                frac_cd = min(1.0, (global_steps - cd_start) / float(self.cooldown_steps))
                lr_now = self.min_lr + 0.5 * (lr_now - self.min_lr) * (1.0 + math.cos(math.pi * frac_cd))
        elif self.mode == "plateau":
            target_batch = self.batch_stages[min(self.batch_stage_idx, len(self.batch_stages) - 1)]
            lr_now = self.lr_stages[min(self.lr_stage_idx, len(self.lr_stages) - 1)]
        else:
            # Cosine decay with constant first batch stage
            target_batch = self.batch_stages[0]
            frac = min(1.0, global_steps / float(self.total_steps))
            base_lr = self.lr_stages[0]
            lr_now = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1.0 + math.cos(math.pi * frac))

        if self.lr_warmup_updates > 0 and upd <= self.lr_warmup_updates:
            lr_now = self.lr_stages[0] * (0.1 + 0.9 * (upd / float(self.lr_warmup_updates)))

        return int(target_batch), float(lr_now), int(self.batch_stage_idx), int(self.lr_stage_idx)

    def on_eval(self, eval_wr: float, global_steps: int) -> str:
        """Called after each eval; in `plateau` mode advances batch-double then LR-halve on plateau."""
        if eval_wr >= self.plateau_best_wr + self.plateau_min_delta:
            self.plateau_best_wr = eval_wr
            self.evals_no_improve = 0
            return ""
        if self.mode != "plateau" or global_steps < self.plateau_min_steps:
            return ""
        self.evals_no_improve += 1
        if self.evals_no_improve >= self.plateau_patience:
            self.evals_no_improve = 0
            if self.batch_stage_idx + 1 < len(self.batch_stages):
                self.batch_stage_idx += 1
                return f"PLATEAU -> BatchDoubled to {self.batch_stages[self.batch_stage_idx]}"
            if self.lr_stage_idx + 1 < len(self.lr_stages):
                self.lr_stage_idx += 1
                return f"PLATEAU -> LRHalved to {self.lr_stages[self.lr_stage_idx]:.2e}"
        return ""

    def state_dict(self) -> dict[str, Any]:
        return {
            "batch_stage_idx": self.batch_stage_idx,
            "lr_stage_idx": self.lr_stage_idx,
            "plateau_best_wr": self.plateau_best_wr,
            "evals_no_improve": self.evals_no_improve,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.batch_stage_idx = int(sd.get("batch_stage_idx", 0))
        self.lr_stage_idx = int(sd.get("lr_stage_idx", 0))
        self.plateau_best_wr = float(sd.get("plateau_best_wr", -1.0))
        self.evals_no_improve = int(sd.get("evals_no_improve", 0))
