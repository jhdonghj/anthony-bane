"""Import flat STSN v25 binary weights (.bin) back into PyTorch E2Ev3EntityTransformer checkpoints (.pt),
including exact round-trip reconstruction and clean character-domain surgery for Regent warm-starting."""
from __future__ import annotations

import argparse
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from sts2.model.transformer import E2Ev3EntityTransformer, E2Ev3ModelConfig


# Character-reused combat global slots (Ironclad vs Silent vs Regent) inside globals[0:160].
# Note: 87 (PLATING_POWER) and 91 (NO_DRAW_POWER) are shared across all characters and kept intact!
_CHAR_REUSED_GLOBAL_COLS = (
    78, 79, 80, 81, 82, 83, 84, 85, 86,
    88, 89, 90, 92, 93, 94, 95, 96, 97,
)
_CHAR_REUSED_RELIC_BITS = (12, 13, 23, 24, 25, 26, 27, 28, 189)

_REGENT_POWERS = (
    "ARSENAL_POWER",
    "BLACK_HOLE_POWER",
    "CHILD_OF_THE_STARS_POWER",
    "CONQUEROR_POWER",
    "CRUSH_UNDER_POWER",
    "DYING_STAR_POWER",
    "FOREGONE_CONCLUSION_POWER",
    "FURNACE_POWER",
    "GENESIS_POWER",
    "MONARCHS_GAZE_POWER",
    "MONARCHS_GAZE_STRENGTH_DOWN_POWER",
    "MONOLOGUE_POWER",
    "ORBIT_POWER",
    "PALE_BLUE_DOT_POWER",
    "PARRY_POWER",
    "PILLAR_OF_CREATION_POWER",
    "REFLECT_POWER",
    "ROYALTIES_POWER",
    "SEEKING_EDGE_POWER",
    "SPECTRUM_SHIFT_POWER",
    "STAR_NEXT_TURN_POWER",
    "SWORD_SAGE_POWER",
    "TYRANNY_POWER",
    "VOID_FORM_POWER",
)

_REGENT_RELICS = (
    "DIVINE_RIGHT",
    "DIVINE_DESTINY",
    "FENCING_MANUAL",
    "GALACTIC_DUST",
    "LUNAR_PASTRY",
    "MINI_REGENT",
    "ORANGE_DOUGH",
    "REGALITE",
    "VITRUVIAN_MINION",
)

_REGENT_POTIONS = (
    "STAR_POTION",
    "KINGS_COURAGE",
    "COSMIC_CONCOCTION",
)

_IRONCLAD_RELICS = (
    "BRIMSTONE",
    "BURNING_BLOOD",
    "CHARONS_ASHES",
    "DEMON_TONGUE",
    "PAPER_PHROG",
    "RED_SKULL",
    "RUINED_HELMET",
    "SELF_FORMING_CLAY",
)

_SILENT_RELICS = (
    "RING_OF_THE_SNAKE",
    "RING_OF_THE_DRAKE",
    "SNECKO_SKULL",
    "TINGSHA",
    "TWISTED_FUNNEL",
    "HELICAL_DART",
    "PAPER_KRANE",
    "TOUGH_BANDAGES",
    "NINJA_SCROLL",
)

_IRONCLAD_POTIONS = ("BLOOD_POTION", "ASHWATER", "SOLDIERS_STEW")
_SILENT_POTIONS = ("POISON_POTION", "CUNNING_POTION", "GHOST_IN_A_JAR")


def _read_tensor(f, expected_shape: tuple[int, ...], name: str) -> torch.Tensor:
    hdr = f.read(4)
    if len(hdr) != 4:
        raise EOFError(f"Unexpected EOF reading length for '{name}'")
    (numel,) = struct.unpack("<I", hdr)
    expected_numel = int(np.prod(expected_shape))
    if numel != expected_numel:
        raise ValueError(f"Tensor '{name}' numel mismatch: file={numel}, expected={expected_numel}")
    raw = f.read(numel * 4)
    if len(raw) != numel * 4:
        raise EOFError(f"Unexpected EOF reading payload for '{name}'")
    arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(expected_shape)
    return torch.from_numpy(arr)


def load_stsn25_bin(bin_path: str | Path) -> tuple[dict[str, torch.Tensor], E2Ev3ModelConfig]:
    """Read an STSN v25 .bin file into (state_dict_tensors, cfg), asserting exact EOF."""
    bin_path = Path(bin_path)
    with bin_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"STSN":
            raise ValueError(f"Invalid magic {magic!r} in {bin_path}")
        hdr_bytes = f.read(25 * 4 + 4 * 4)
        if len(hdr_bytes) != 116:
            raise EOFError(f"Truncated STSN header in {bin_path}")
        vals = struct.unpack("<25I4f", hdr_bytes)
        (
            ver, d_model, n_heads, n_layers, d_ff, d_sem,
            global_f, global_tokens, pooled_slots, max_active, token_f, relic_bits,
            max_deck_bag, max_relic_bag, max_powers, max_enemies, power_vocab,
            max_cands, cand_f, entity_vocab, token_type_vocab, cand_sem_vocab,
            mile_bins, combat_bins, flags,
            mile_min, mile_max, combat_min, combat_max,
        ) = vals
        if ver != 25:
            raise ValueError(f"Expected STSN v25, got version={ver}")

        cfg = E2Ev3ModelConfig(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            d_sem=d_sem,
            d_priv=(192 if d_model >= 384 else (128 if d_model >= 256 else 64)),
            global_f=global_f,
            global_tokens=global_tokens,
            pooled_slots=pooled_slots,
            max_active=max_active,
            token_f=token_f,
            relic_bits=relic_bits,
            max_deck_bag=max_deck_bag,
            max_relic_bag=max_relic_bag,
            max_powers=max_powers,
            max_enemies=max_enemies,
            power_vocab=power_vocab,
            max_cands=max_cands,
            cand_f=cand_f,
            entity_vocab=entity_vocab,
            token_type_vocab=token_type_vocab,
            cand_sem_vocab=cand_sem_vocab,
            mile_bins=mile_bins,
            combat_bins=combat_bins,
            mile_min=mile_min,
            mile_max=mile_max,
            combat_min=combat_min,
            combat_max=combat_max,
            use_power_attach=bool(flags & 1),
            use_boss_preview=bool((flags >> 1) & 1),
            use_pile_split=bool((flags >> 2) & 1),
            use_conseq_1ply=bool((flags >> 3) & 1),
            use_pos_equivariant=bool((flags >> 4) & 1),
            use_priv_critic=True,
            use_aux_hp=True,
        )

        d = d_model
        g_in = global_f + relic_bits
        scorer_in = 3 * d + d_sem + cand_f
        seq_len = global_tokens + pooled_slots + max_active

        sd: dict[str, torch.Tensor] = {}

        def take(key: str, shape: tuple[int, ...]) -> None:
            sd[key] = _read_tensor(f, shape, key)

        take("global_enc.0.weight", (2 * d, g_in))
        take("global_enc.0.bias", (2 * d,))
        take("global_enc.1.weight", (2 * d,))
        take("global_enc.3.weight", (d * global_tokens, 2 * d))
        take("global_enc.3.bias", (d * global_tokens,))
        take("global_norm.weight", (d,))

        take("entity_emb.weight", (entity_vocab, d))
        take("type_emb.weight", (token_type_vocab, d))
        take("feat_enc.0.weight", (d, token_f))
        take("feat_enc.0.bias", (d,))
        take("feat_enc.1.weight", (d,))
        take("feat_enc.3.weight", (d, d))
        take("feat_enc.3.bias", (d,))
        take("token_norm.weight", (d,))

        take("deck_upg_emb.weight", (2, d))
        take("deck_ench_emb.weight", (24, d))
        take("pool_slot_emb.weight", (pooled_slots, d))
        take("pool_count_proj.weight", (d, 1))
        take("pool_count_proj.bias", (d,))
        take("pool_norm.weight", (d,))

        if cfg.use_power_attach:
            take("power_enc.power_id_emb.weight", (power_vocab, d))
            take("power_enc.power_amt_proj.weight", (2 * d, 3))
            take("power_enc.power_amt_proj.bias", (2 * d,))

        if not cfg.use_pos_equivariant:
            take("seq_pos_emb", (1, seq_len, d))
            take("cand_pos_emb", (1, max_cands, d_sem))

        for i in range(n_layers):
            p = f"blocks.{i}"
            take(f"{p}.norm1.weight", (d,))
            take(f"{p}.qkv.weight", (3 * d, d))
            take(f"{p}.proj.weight", (d, d))
            take(f"{p}.norm2.weight", (d,))
            take(f"{p}.ffn.gate_up.weight", (2 * d_ff, d))
            take(f"{p}.ffn.down.weight", (d, d_ff))

        take("final_norm.weight", (d,))

        take("mq_pool.queries", (1, 5, d))
        take("mq_pool.q_proj.weight", (d, d))
        take("mq_pool.kv_proj.weight", (2 * d, d))
        take("mq_pool.out_proj.weight", (d, d))
        take("mq_pool.norm.weight", (d,))

        take("cand_sem_emb.weight", (cand_sem_vocab, d_sem))
        for prefix in ("combat_scorer", "macro_scorer"):
            take(f"{prefix}.fc1.weight", (d, scorer_in))
            take(f"{prefix}.fc1.bias", (d,))
            take(f"{prefix}.norm1.weight", (d,))
            take(f"{prefix}.fc2.weight", (d // 2, d))
            take(f"{prefix}.fc2.bias", (d // 2,))
            take(f"{prefix}.out.weight", (1, d // 2))
            take(f"{prefix}.out.bias", (1,))

        for prefix, out_dim in (
            ("v_win_head", 1),
            ("v_mile_head", mile_bins),
            ("v_combat_head", combat_bins),
        ):
            take(f"{prefix}.0.weight", (d, 2 * d))
            take(f"{prefix}.0.bias", (d,))
            take(f"{prefix}.1.weight", (d,))
            take(f"{prefix}.3.weight", (out_dim, d))
            take(f"{prefix}.3.bias", (out_dim,))

        trailing = f.read(1)
        if trailing:
            raise ValueError(f"Trailing unexpected bytes after STSN v25 weights in {bin_path}")

    return sd, cfg


def _parse_cpp_ids() -> dict[str, dict[str, int]]:
    text = (ROOT / "cpp/include/sts2/core/generated_ids.hpp").read_text(encoding="utf-8")
    out: dict[str, dict[str, int]] = {}
    for enum_name in ("CardId", "PowerId", "RelicId", "PotionId"):
        m = re.search(rf"enum class {enum_name} : uint16_t \{{(.*?)\}};", text, flags=re.S)
        if not m:
            raise RuntimeError(f"Could not find enum {enum_name} in generated_ids.hpp")
        mapping: dict[str, int] = {}
        for name, val in re.findall(r"\b([A-Z0-9_]+)\s*=\s*(\d+)", m.group(1)):
            mapping[name] = int(val)
        out[enum_name] = mapping

    schema_text = (ROOT / "cpp/include/sts2/obs/schema.hpp").read_text(encoding="utf-8")
    offsets: dict[str, int] = {}
    for k in ("ENT_OFF_CARD", "ENT_OFF_MONSTER", "ENT_OFF_POTION", "ENT_OFF_RELIC"):
        m = re.search(rf"constexpr int32_t {k}\s*=\s*(\d+)", schema_text)
        if not m:
            raise RuntimeError(f"Could not find {k} in schema.hpp")
        offsets[k] = int(m.group(1))
    out["offsets"] = offsets
    return out


def _parse_card_types() -> dict[str, str]:
    text = (ROOT / "cpp/include/sts2/sim/cards_ironclad.hpp").read_text(encoding="utf-8")
    out: dict[str, str] = {}
    for cid, ctype in re.findall(r"case CardId::([A-Z0-9_]+):\s*return\s*\{[^,]+,\s*(CT_[A-Z]+)", text):
        out[cid] = ctype
    return out


def _parse_regent_only_cards() -> list[str]:
    text = (ROOT / "cpp/include/sts2/sim/cards_regent.hpp").read_text(encoding="utf-8")
    m = re.search(r"kAllRegentCards\[\]\s*=\s*\{(.*?)\};", text, flags=re.S)
    if not m:
        raise RuntimeError("Could not parse kAllRegentCards from cards_regent.hpp")
    names = re.findall(r"CardId::([A-Z0-9_]+)", m.group(1))
    extra = ["SOVEREIGN_BLADE", "MINION_DIVE_BOMB", "MINION_SACRIFICE", "MINION_STRIKE", "DEBRIS"]
    shared_ancient = {"METEOR_SHOWER", "THE_SEALED_THRONE"}
    seen: set[str] = set()
    res: list[str] = []
    for n in [*names, *extra]:
        if n not in shared_ancient and n not in seen:
            seen.add(n)
            res.append(n)
    return res


def _parse_silent_cards() -> list[str]:
    text = (ROOT / "cpp/include/sts2/sim/cards_silent.hpp").read_text(encoding="utf-8")
    m = re.search(r"kAllSilentCards\[\]\s*=\s*\{(.*?)\};", text, flags=re.S)
    if not m:
        return []
    return re.findall(r"CardId::([A-Z0-9_]+)", m.group(1))


def apply_regent_warmstart_surgery(
    model: E2Ev3EntityTransformer,
    seed: int = 2026,
    silent_donor: bool = True,
) -> dict[str, int]:
    """
    Adapt a pretrained E2Ev3EntityTransformer (e.g., 89% A10 Silent donor) for Regent:
      - Zero character-reused global slots & class-relic bits in `global_enc.0.weight`
      - Initialize Regent-only card embeddings to the trained donor mean per CardType (+ noise)
      - Initialize Regent-only relics/potions to trained Relic/Potion means (+ noise)
      - Re-initialize Regent-only PowerId embeddings
    All shared Monster, Event, Map, Shop, Colorless, Ancient, Status/Curse embeddings and the
    Transformer backbone / pointer scorers / calibrated value heads stay 100% intact.
    """
    ids = _parse_cpp_ids()
    ctypes_map = _parse_card_types()
    regent_cards = _parse_regent_only_cards()
    silent_cards = set(_parse_silent_cards()) | {"SHIV"}

    card_ids = ids["CardId"]
    power_ids = ids["PowerId"]
    relic_ids = ids["RelicId"]
    potion_ids = ids["PotionId"]
    off_card = ids["offsets"]["ENT_OFF_CARD"]
    off_pot = ids["offsets"]["ENT_OFF_POTION"]
    off_rel = ids["offsets"]["ENT_OFF_RELIC"]

    gen = torch.Generator(device="cpu").manual_seed(seed)
    regent_set = set(regent_cards)

    with torch.no_grad():
        # 1. Global stem column surgery (zero reused character globals & reused class-relic bit columns)
        gf = model.cfg.global_f
        if silent_donor:
            # Silent has globals[79]==1.0 in both combat and macro states; fold into bias before zeroing col 79.
            model.global_enc[0].bias.add_(model.global_enc[0].weight[:, 79])
        for col in _CHAR_REUSED_GLOBAL_COLS:
            model.global_enc[0].weight[:, col].zero_()
        for bit in _CHAR_REUSED_RELIC_BITS:
            model.global_enc[0].weight[:, gf + bit].zero_()

        # 2. Card embeddings: mean-by-CardType over trained donor cards (+ small noise)
        ent_w = model.entity_emb.weight
        d = ent_w.shape[1]
        donor_vecs: dict[str, list[torch.Tensor]] = {"CT_ATTACK": [], "CT_SKILL": [], "CT_POWER": [], "CT_STATUS": []}
        for cname, cid_num in card_ids.items():
            if cname in ("NONE",) or cname in regent_set:
                continue
            if not silent_donor and cname in silent_cards:
                continue
            ctype = ctypes_map.get(cname, "CT_SKILL")
            if ctype not in donor_vecs:
                ctype = "CT_STATUS"
            eid = off_card + cid_num
            if 0 < eid < ent_w.shape[0]:
                v = ent_w[eid]
                if v.abs().sum().item() > 1e-6:
                    donor_vecs[ctype].append(v)

        fallback_mean = torch.stack(
            donor_vecs["CT_ATTACK"] + donor_vecs["CT_SKILL"] + donor_vecs["CT_POWER"]
        ).mean(dim=0)
        mean_by_type = {
            k: (torch.stack(vs).mean(dim=0) if vs else fallback_mean)
            for k, vs in donor_vecs.items()
        }

        n_cards_init = 0
        for rname in regent_cards:
            cid_num = card_ids[rname]
            eid = off_card + cid_num
            ctype = ctypes_map.get(rname, "CT_STATUS" if rname == "DEBRIS" else "CT_SKILL")
            base_v = mean_by_type.get(ctype, fallback_mean)
            noise = torch.randn((d,), generator=gen, dtype=ent_w.dtype) * 0.01
            ent_w[eid].copy_(base_v + noise)
            n_cards_init += 1

        # 3. Regent Relics & Potions (exclude other-character & untrained embeddings via norm filter)
        excl_rel_set = set(_REGENT_RELICS) | set(_IRONCLAD_RELICS if silent_donor else _SILENT_RELICS)
        shared_rel_vecs = [
            ent_w[off_rel + rid]
            for rname, rid in relic_ids.items()
            if rname != "NONE" and rname not in excl_rel_set
            and 0 < off_rel + rid < ent_w.shape[0]
            and ent_w[off_rel + rid].norm().item() > 0.25
        ]
        rel_mean = torch.stack(shared_rel_vecs).mean(dim=0)
        n_rel_init = 0
        for rname in _REGENT_RELICS:
            eid = off_rel + relic_ids[rname]
            ent_w[eid].copy_(rel_mean + torch.randn((d,), generator=gen, dtype=ent_w.dtype) * 0.01)
            n_rel_init += 1

        excl_pot_set = set(_REGENT_POTIONS) | set(_IRONCLAD_POTIONS if silent_donor else _SILENT_POTIONS)
        shared_pot_vecs = [
            ent_w[off_pot + pid]
            for pname, pid in potion_ids.items()
            if pname != "NONE" and pname not in excl_pot_set
            and 0 < off_pot + pid < ent_w.shape[0]
            and ent_w[off_pot + pid].norm().item() > 0.25
        ]
        pot_mean = torch.stack(shared_pot_vecs).mean(dim=0)
        n_pot_init = 0
        for pname in _REGENT_POTIONS:
            eid = off_pot + potion_ids[pname]
            ent_w[eid].copy_(pot_mean + torch.randn((d,), generator=gen, dtype=ent_w.dtype) * 0.01)
            n_pot_init += 1

        # 4. Regent PowerId embeddings
        n_pwr_init = 0
        if model.power_enc is not None:
            pw = model.power_enc.power_id_emb.weight
            for pname in _REGENT_POWERS:
                pid = power_ids[pname]
                pw[pid].copy_(torch.randn((d,), generator=gen, dtype=pw.dtype) * 0.02)
                n_pwr_init += 1

    return {
        "cards_reinit": n_cards_init,
        "relics_reinit": n_rel_init,
        "potions_reinit": n_pot_init,
        "powers_reinit": n_pwr_init,
    }


def build_pt_from_stsn25_bin(
    bin_path: str | Path,
    out_path: str | Path,
    *,
    character: str = "regent",
    surgery: str = "regent",
    seed: int = 2026,
) -> dict[str, Any]:
    sd_bin, cfg = load_stsn25_bin(bin_path)
    model = E2Ev3EntityTransformer(cfg)
    pub_dim = 2 * cfg.d_model

    with torch.no_grad():
        cur_sd = model.state_dict()
        for k, v in sd_bin.items():
            if k not in cur_sd:
                raise KeyError(f"Unexpected tensor key '{k}' from STSN bin")
            if k in ("v_win_head.0.weight", "v_mile_head.0.weight", "v_combat_head.0.weight"):
                # Keep first 2*d_model columns exact to public value head; zero privileged slice at init.
                cur_sd[k].zero_()
                cur_sd[k][:, :pub_dim].copy_(v)
            else:
                if cur_sd[k].shape != v.shape:
                    raise ValueError(f"Shape mismatch on '{k}': bin={tuple(v.shape)}, model={tuple(cur_sd[k].shape)}")
                cur_sd[k].copy_(v)

    surgery_stats: dict[str, int] = {}
    if surgery == "regent":
        surgery_stats = apply_regent_warmstart_surgery(model, seed=seed, silent_donor=("silent" in str(bin_path).lower()))

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    clean_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "version": "e2e_v3",
        "character": character,
        "cfg": cfg.__dict__,
        "model": clean_sd,
        "ema_model": {k: v.clone() for k, v in clean_sd.items()},
        "update": 0,
        "global_steps": 0,
        "best_eval_wr": -1.0,
        "last_eval_wr": 0.0,
        "source_bin": str(bin_path),
        "surgery": surgery,
        "surgery_stats": surgery_stats,
    }
    tmp_p = Path(str(out_p) + ".tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, out_p)
    print(
        f"[import_stsn25_bin] {bin_path} -> {out_p} | arch={cfg.n_layers}Lx{cfg.d_model}D "
        f"char={character} surgery={surgery} {surgery_stats}",
        flush=True,
    )
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Import STSN v25 (.bin) -> E2E v3 PyTorch checkpoint (.pt)")
    p.add_argument("--bin", type=str, required=True, help="Input STSN v25 .bin file")
    p.add_argument("--out", type=str, required=True, help="Output .pt checkpoint path")
    p.add_argument("--character", type=str, default="regent", choices=["ironclad", "silent", "mixed", "fool", "mixed_all", "regent"])
    p.add_argument("--surgery", type=str, default="regent", choices=["none", "regent"])
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    build_pt_from_stsn25_bin(
        args.bin,
        args.out,
        character=args.character,
        surgery=args.surgery,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
