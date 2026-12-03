"""
Export trained PyTorch E2Ev3EntityTransformer checkpoint (.pt) into flat little-endian
binary weight file (magic "STSN", version=25) for native C++20 AVX2/AVX-VNNI inference
(`cpp/include/sts2/infer/net_infer.hpp` / `libsts2_infer.so`) and native inference deployment.

Supports all E2Ev3ModelConfig presets (`v3_d256`, `v3_d384`, `v3_d512`, `tiny`,
`baseline_ad256`, `v2ad_priv256`).

Inference-only lossless slimming (Strict No-S/L):
  - Drops training-only `priv_enc.*` and `aux_hp_head.*` (unused when `has_priv=0`).
  - Slices `v_win_head.0.weight`, `v_mile_head.0.weight`, `v_combat_head.0.weight` to their
    first `2 * d_model` columns (mathematically bit-exact to `has_priv=0`!).

Format overview (all tensors stored as <uint32 numel> + contiguous little-endian float32):
  1. Magic (4B = "STSN")
  2. Header (24x u32 + 4x f32):
     u32[24]: [version=25, d_model, n_heads, n_layers, d_ff, d_sem,
               global_f, global_tokens, pooled_slots, max_active, token_f, relic_bits,
               max_deck_bag, max_relic_bag, max_powers, max_enemies, power_vocab,
               max_cands, cand_f, entity_vocab, token_type_vocab, cand_sem_vocab,
               mile_bins, combat_bins]
     u32[1]:  flags bitmask:
               bit0 = use_power_attach
               bit1 = use_boss_preview
               bit2 = use_pile_split
               bit3 = use_conseq_1ply
               bit4 = use_pos_equivariant
     f32[4]:  [mile_min, mile_max, combat_min, combat_max]
  3. Exact FP32 tensors:
     - global_enc (5) + global_norm (1)
     - entity_emb, type_emb, feat_enc, token_norm (8)
     - 5-slot mean-pooled bag: deck_upg_emb, deck_ench_emb, pool_slot_emb, pool_count_proj (2), pool_norm (6)
     - if use_power_attach: power_enc (3: power_id_emb, power_amt_proj.weight/bias)
     - if not use_pos_equivariant: seq_pos_emb, cand_pos_emb (2)
     - blocks[0..n_layers-1] (6 each: norm1, qkv, proj, norm2, ffn.gate_up, ffn.down)
     - final_norm (1)
     - mq_pool (5: queries, q_proj, kv_proj, out_proj, norm)
     - cand_sem_emb (1), combat_scorer (7), macro_scorer (7)
     - v_win_head (5, fc0 sliced to [d, 2d]), v_mile_head (5, fc0 sliced to [d, 2d]),
       v_combat_head (5, fc0 sliced to [d, 2d])
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from typing import Any

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if os.path.join(ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "python"))

from sts2.model.transformer import E2Ev3ModelConfig, strip_state_dict_prefix as _strip_compile_prefix


def _extract_payload_v3(
    raw: Any, use_ema: bool = True
) -> tuple[dict[str, torch.Tensor], E2Ev3ModelConfig, dict[str, Any]]:
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(raw)}")

    meta: dict[str, Any] = {
        "version": raw.get("version"),
        "update": raw.get("update"),
        "global_steps": raw.get("global_steps"),
        "best_eval_wr": raw.get("best_eval_wr"),
        "eval": raw.get("eval"),
    }

    if use_ema and "ema_model" in raw and isinstance(raw["ema_model"], dict):
        sd = _strip_compile_prefix(raw["ema_model"])
        meta["weights_source"] = "ema_model"
    elif "model" in raw and isinstance(raw["model"], dict):
        sd = _strip_compile_prefix(raw["model"])
        meta["weights_source"] = "model"
    else:
        sd = _strip_compile_prefix(raw)
        meta["weights_source"] = "raw_state_dict"

    if "deck_upg_emb.weight" not in sd or "pool_norm.weight" not in sd:
        raise ValueError(
            "Checkpoint does not appear to be an E2Ev3EntityTransformer "
            "(missing deck_upg_emb.weight / pool_norm.weight)."
        )

    cfg_dict = raw.get("cfg") or raw.get("model_cfg")
    if isinstance(cfg_dict, dict):
        valid_fields = set(E2Ev3ModelConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        cfg = E2Ev3ModelConfig(**filtered)
    else:
        d_model = int(sd["entity_emb.weight"].shape[1])
        n_layers = 0
        while f"blocks.{n_layers}.norm1.weight" in sd:
            n_layers += 1
        d_ff = int(sd["blocks.0.ffn.down.weight"].shape[1])
        d_sem = int(sd["cand_sem_emb.weight"].shape[1])
        cfg = E2Ev3ModelConfig(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=max(1, d_model // 64),
            d_ff=d_ff,
            d_sem=d_sem,
            entity_vocab=int(sd["entity_emb.weight"].shape[0]),
            token_type_vocab=int(sd["type_emb.weight"].shape[0]),
            cand_sem_vocab=int(sd["cand_sem_emb.weight"].shape[0]),
            mile_bins=int(sd["v_mile_head.3.weight"].shape[0]),
            combat_bins=int(sd["v_combat_head.3.weight"].shape[0]),
            use_power_attach=("power_enc.power_id_emb.weight" in sd),
            use_priv_critic=("priv_enc.eid_proj.weight" in sd),
            use_aux_hp=("aux_hp_head.0.weight" in sd),
            use_pos_equivariant=("seq_pos_emb" not in sd),
        )
    return sd, cfg, meta


def _write_tensor(f, tensor: torch.Tensor, expected_numel: int, name: str) -> int:
    arr = np.ascontiguousarray(tensor.detach().cpu().to(torch.float32).numpy().reshape(-1))
    if arr.size != expected_numel:
        raise ValueError(f"Tensor '{name}' numel mismatch: got {arr.size}, expected {expected_numel}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Tensor '{name}' contains NaN or Inf!")
    f.write(struct.pack("<I", arr.size))
    f.write(arr.tobytes())
    return int(arr.size)


def export_e2e_v3_bin(ckpt_path: str, out_path: str, use_ema: bool = True) -> dict[str, Any]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd, cfg, meta = _extract_payload_v3(raw, use_ema=use_ema)

    d = cfg.d_model
    d_ff = cfg.d_ff
    d_sem = cfg.d_sem
    g_in = cfg.global_f + cfg.relic_bits
    scorer_in = 3 * d + d_sem + cfg.cand_f
    seq_len = cfg.global_tokens + cfg.pooled_slots + cfg.max_active

    flags = (
        (1 if cfg.use_power_attach else 0)
        | ((1 if cfg.use_boss_preview else 0) << 1)
        | ((1 if cfg.use_pile_split else 0) << 2)
        | ((1 if cfg.use_conseq_1ply else 0) << 3)
        | ((1 if cfg.use_pos_equivariant else 0) << 4)
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    total_params = 0
    written_keys: list[str] = []

    def emit(key: str, expected_numel: int, tensor_override: torch.Tensor | None = None) -> None:
        nonlocal total_params
        if tensor_override is None:
            if key not in sd:
                raise KeyError(f"Missing expected tensor '{key}' in checkpoint {ckpt_path}")
            t = sd[key]
        else:
            t = tensor_override
        total_params += _write_tensor(f, t, expected_numel, key)
        written_keys.append(key)

    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            # Magic + Header (25x u32 + 4x f32)
            f.write(b"STSN")
            f.write(
                struct.pack(
                    "<25I4f",
                    25,  # version = 25 (E2E v3 Native T=48 Entity Transformer)
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.n_layers,
                    cfg.d_ff,
                    cfg.d_sem,
                    cfg.global_f,
                    cfg.global_tokens,
                    cfg.pooled_slots,
                    cfg.max_active,
                    cfg.token_f,
                    cfg.relic_bits,
                    cfg.max_deck_bag,
                    cfg.max_relic_bag,
                    cfg.max_powers,
                    cfg.max_enemies,
                    cfg.power_vocab,
                    cfg.max_cands,
                    cfg.cand_f,
                    cfg.entity_vocab,
                    cfg.token_type_vocab,
                    cfg.cand_sem_vocab,
                    cfg.mile_bins,
                    cfg.combat_bins,
                    flags,
                    float(cfg.mile_min),
                    float(cfg.mile_max),
                    float(cfg.combat_min),
                    float(cfg.combat_max),
                )
            )

            # 1. Global stem + global_norm
            emit("global_enc.0.weight", (2 * d) * g_in)
            emit("global_enc.0.bias", 2 * d)
            emit("global_enc.1.weight", 2 * d)
            emit("global_enc.3.weight", (d * cfg.global_tokens) * (2 * d))
            emit("global_enc.3.bias", d * cfg.global_tokens)
            emit("global_norm.weight", d)

            # 2. Active Entity stem
            emit("entity_emb.weight", cfg.entity_vocab * d)
            emit("type_emb.weight", cfg.token_type_vocab * d)
            emit("feat_enc.0.weight", d * cfg.token_f)
            emit("feat_enc.0.bias", d)
            emit("feat_enc.1.weight", d)
            emit("feat_enc.3.weight", d * d)
            emit("feat_enc.3.bias", d)
            emit("token_norm.weight", d)

            # 3. 5 Mean-Pooled Bag Slots
            emit("deck_upg_emb.weight", 2 * d)
            emit("deck_ench_emb.weight", 24 * d)
            emit("pool_slot_emb.weight", cfg.pooled_slots * d)
            emit("pool_count_proj.weight", d * 1)
            emit("pool_count_proj.bias", d)
            emit("pool_norm.weight", d)

            # 4. Optional PowerAttachmentEncoder
            if cfg.use_power_attach:
                emit("power_enc.power_id_emb.weight", cfg.power_vocab * d)
                emit("power_enc.power_amt_proj.weight", (2 * d) * 3)
                emit("power_enc.power_amt_proj.bias", 2 * d)

            # 5. Optional non-equivariant positional embeddings (only for baseline ablation)
            if not cfg.use_pos_equivariant:
                emit("seq_pos_emb", seq_len * d)
                emit("cand_pos_emb", cfg.max_cands * d_sem)

            # 6. Transformer blocks
            for i in range(cfg.n_layers):
                p = f"blocks.{i}"
                emit(f"{p}.norm1.weight", d)
                emit(f"{p}.qkv.weight", (3 * d) * d)
                emit(f"{p}.proj.weight", d * d)
                emit(f"{p}.norm2.weight", d)
                emit(f"{p}.ffn.gate_up.weight", (2 * d_ff) * d)
                emit(f"{p}.ffn.down.weight", d * d_ff)

            # 7. Final norm
            emit("final_norm.weight", d)

            # 8. Multi-Query Cross-Attention Pooling (5 learned queries)
            emit("mq_pool.queries", 5 * d)
            emit("mq_pool.q_proj.weight", d * d)
            emit("mq_pool.kv_proj.weight", (2 * d) * d)
            emit("mq_pool.out_proj.weight", d * d)
            emit("mq_pool.norm.weight", d)

            # 9. Pointer scorers
            emit("cand_sem_emb.weight", cfg.cand_sem_vocab * d_sem)
            for prefix in ("combat_scorer", "macro_scorer"):
                emit(f"{prefix}.fc1.weight", d * scorer_in)
                emit(f"{prefix}.fc1.bias", d)
                emit(f"{prefix}.norm1.weight", d)
                emit(f"{prefix}.fc2.weight", (d // 2) * d)
                emit(f"{prefix}.fc2.bias", d // 2)
                emit(f"{prefix}.out.weight", 1 * (d // 2))
                emit(f"{prefix}.out.bias", 1)

            # 10. 3 Decoupled Value Heads (slice fc0 columns to [:2*d] -> exact has_priv=0!)
            for prefix, out_dim in (
                ("v_win_head", 1),
                ("v_mile_head", cfg.mile_bins),
                ("v_combat_head", cfg.combat_bins),
            ):
                w0_key = f"{prefix}.0.weight"
                if w0_key not in sd:
                    raise KeyError(f"Missing expected tensor '{w0_key}' in checkpoint {ckpt_path}")
                w0 = sd[w0_key]
                if w0.ndim != 2 or w0.shape[0] != d or w0.shape[1] < 2 * d:
                    raise ValueError(f"Unexpected shape for '{w0_key}': {tuple(w0.shape)}")
                emit(w0_key, d * (2 * d), tensor_override=w0[:, : 2 * d].contiguous())
                emit(f"{prefix}.0.bias", d)
                emit(f"{prefix}.1.weight", d)
                emit(f"{prefix}.3.weight", out_dim * d)
                emit(f"{prefix}.3.bias", out_dim)

        # Strict accounting BEFORE atomic rename: only training-only priv_enc.* and aux_hp_head.* may be omitted!
        extra_keys = sorted(
            k for k in (set(sd.keys()) - set(written_keys))
            if not (k.startswith("priv_enc.") or k.startswith("aux_hp_head."))
        )
        if extra_keys:
            raise RuntimeError(
                f"[export_e2e_v3_bin] Unhandled non-training tensors in checkpoint: {extra_keys}. "
                "Refusing to silently drop weights!"
            )

        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    sz = os.path.getsize(out_path)
    print(
        f"[export_e2e_v3_bin] Exported STSN v25 ({meta['weights_source']}) -> {out_path}\n"
        f"  arch: {cfg.n_layers}L x {cfg.d_model}D (H={cfg.n_heads}, d_ff={cfg.d_ff}, d_sem={cfg.d_sem}, T={seq_len})\n"
        f"  flags: power={cfg.use_power_attach}, boss={cfg.use_boss_preview}, "
        f"pile_split={cfg.use_pile_split}, 1ply={cfg.use_conseq_1ply}, equiv={cfg.use_pos_equivariant}\n"
        f"  exported tensors={len(written_keys)}, params={total_params:,}, size={sz:,} B ({sz / (1024*1024):.2f} MB)"
    )
    if meta.get("best_eval_wr") is not None:
        print(
            f"  ckpt info: update={meta.get('update')}, steps={meta.get('global_steps')}, "
            f"best_eval_wr={meta.get('best_eval_wr'):.4%}"
        )
    return {"cfg": cfg, "meta": meta, "params": total_params, "size_bytes": sz}


def main() -> None:
    p = argparse.ArgumentParser(description="Export E2Ev3EntityTransformer (.pt) -> STSN v25 (.bin)")
    p.add_argument("--ckpt", type=str, required=True, help="Path to E2E v3 .pt checkpoint")
    p.add_argument("--out", type=str, required=True, help="Output .bin path")
    p.add_argument("--no-ema", action="store_true", help="Export raw `model` weights instead of `ema_model`")
    args = p.parse_args()
    export_e2e_v3_bin(args.ckpt, args.out, use_ema=not args.no_ema)


if __name__ == "__main__":
    main()
