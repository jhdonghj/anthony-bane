#!/usr/bin/env bash
set -euo pipefail

# Distributed Multi-Group Card-Pool Banning WSD fine-tuning launcher (via torchrun).
# Temporarily bans orthogonal subsets of high-frequency crutch cards on a fraction of
# full runs to force Plan-B/C archetype discovery, followed by an unbiased cosine cooldown.
WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}"
TORCHRUN="${TORCHRUN:-torchrun}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29631}"

SAVE_DIR="${1:?Usage: $0 <SAVE_DIR> <CHARACTER: silent|fool|ironclad|necrobinder|regent|defect> <INIT_CKPT> [EXTRA_ARGS...]}"
CHARACTER="${2:?Usage: $0 <SAVE_DIR> <CHARACTER: silent|fool|ironclad|necrobinder|regent|defect> <INIT_CKPT> [EXTRA_ARGS...]}"
INIT_CKPT="${3:?Usage: $0 <SAVE_DIR> <CHARACTER: silent|fool|ironclad|necrobinder|regent|defect> <INIT_CKPT> [EXTRA_ARGS...]}"
shift 3

DEFAULT_SILENT_BANS="NOXIOUS_FUMES,ACCELERANT,DEADLY_POISON,BOUNCING_FLASK,POISONED_STAB,SNAKEBITE,HAZE,BUBBLE_BUBBLE,OUTBREAK,MIRAGE;FOOTWORK,BACKFLIP,DODGE_AND_ROLL,DEFLECT,BLUR,MIRAGE,SIDESTEP,LEG_SWEEP;FOOTWORK,NOXIOUS_FUMES,ACCELERANT,BACKFLIP,DEADLY_POISON,BOUNCING_FLASK,POISONED_STAB,DEFLECT"
DEFAULT_FOOL_BANS="MYTHIC_FORM,WAH_SYMPHONY,MOTIF,WAH_CHO,CHO_KI,CHO_LIMBS,WAH_CHO_KI,ENCORE,DEEP_STRETCH,CHO_FIRM;HOBBLING_SHOT,SERRATED_ARROWS,WHISTLING_ARROWS,TRICK_SHOT,MELODIC_SHOT,QUIVER,NAIL,QUICK_SHOT,BLOT_OUT_THE_SKY,HONING;MYTHIC_FORM,ECSTASY,BRIGHTEN_UP,BOUNCE,WAH_SYMPHONY,HOBBLING_SHOT,WHISTLING_ARROWS,MELODIC_SHOT;MELODIC_SHOT,HIDDEN_ROOTS,SERRATED_ARROWS,MYTHIC_FORM,CHO_LIMBS,WAH_CHO,HOBBLING_SHOT,TRICK_SHOT"
DEFAULT_NECRO_BANS="NEUROSURGE,ERADICATE,LETHALITY,DEMESNE,DREDGE,BORROWED_TIME,DELAY,DANSE_MACABRE,FRIENDSHIP;DEFY,PUTREFY,ENFEEBLING_TOUCH,DEBILITATE,DELAY,SACRIFICE,SPIRIT_OF_ASH,REAPER_FORM;REANIMATE,DIRGE,FETCH,SACRIFICE,HIGH_FIVE,NECRO_MASTERY,INVOKE,SEVERANCE,REAP;NEUROSURGE,DEFY,PUTREFY,ERADICATE,LETHALITY,DEMESNE,DREDGE,BORROWED_TIME,REANIMATE,DIRGE"
DEFAULT_REGENT_BANS="THE_SMITH,SUMMON_FORTH,CONQUEROR,SEEKING_EDGE,SWORD_SAGE,PARRY,FURNACE,BULWARK,REFINE_BLADE;BLACK_HOLE,CHILD_OF_THE_STARS,GENESIS,ORBIT,VOID_FORM,ROYAL_GAMBLE,ALIGNMENT,QUASAR,DECISIONS_DECISIONS;SEVEN_STARS,COMET,STARDUST,HEAVENLY_DRILL,LUNAR_BLAST,RADIATE,BOMBARDMENT,DEVASTATE,SUPERMASSIVE;THE_SMITH,CONQUEROR,SWORD_SAGE,BLACK_HOLE,VOID_FORM,SEVEN_STARS,COMET,STARDUST,BOMBARDMENT"
DEFAULT_DEFECT_BANS="DEFRAGMENT,CAPACITOR,GLACIER,COOLHEADED,COLD_SNAP,CHILL,LOOP,CONSUMING_SHADOW,COOLANT;ECHO_FORM,CREATIVE_AI,BUFFER,SKIM,HOLOGRAM,SUBROUTINE,SYNTHESIS,DOUBLE_ENERGY,BULK_UP;CLAW,ALL_FOR_ONE,SCRAPE,FTL,BEAM_CELL,GO_FOR_THE_EYES,FERAL,HYPERBEAM,ICE_LANCE;DEFRAGMENT,ECHO_FORM,GLACIER,CAPACITOR,CLAW,ALL_FOR_ONE,BUFFER,SKIM"

case "${CHARACTER}" in
  silent)      BAN_GROUPS="${BAN_GROUPS:-${DEFAULT_SILENT_BANS}}"; LR="${LR:-1.2e-5}"; ENT_M="${ENT_M:-0.006}"; ENT_C="${ENT_C:-0.0010}" ;;
  fool)        BAN_GROUPS="${BAN_GROUPS:-${DEFAULT_FOOL_BANS}}";   LR="${LR:-1.2e-5}"; ENT_M="${ENT_M:-0.007}"; ENT_C="${ENT_C:-0.0012}" ;;
  ironclad)    BAN_GROUPS="${BAN_GROUPS:-}";                       LR="${LR:-1.2e-5}"; ENT_M="${ENT_M:-0.006}"; ENT_C="${ENT_C:-0.0010}" ;;
  necrobinder) BAN_GROUPS="${BAN_GROUPS:-${DEFAULT_NECRO_BANS}}";  LR="${LR:-1.2e-5}"; ENT_M="${ENT_M:-0.006}"; ENT_C="${ENT_C:-0.0010}" ;;
  regent)      BAN_GROUPS="${BAN_GROUPS:-${DEFAULT_REGENT_BANS}}"; LR="${LR:-1.2e-5}"; ENT_M="${ENT_M:-0.006}"; ENT_C="${ENT_C:-0.0010}" ;;
  defect)      BAN_GROUPS="${BAN_GROUPS:-${DEFAULT_DEFECT_BANS}}"; LR="${LR:-1.2e-5}"; ENT_M="${ENT_M:-0.006}"; ENT_C="${ENT_C:-0.0010}" ;;
  *)
    echo "ERROR: Invalid CHARACTER='${CHARACTER}' (expected silent|fool|ironclad|necrobinder|regent|defect)." >&2
    exit 1
    ;;
esac

cd "${WORKDIR}"
mkdir -p "${SAVE_DIR}"
export PYTHONPATH="${WORKDIR}/python${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

exec "${TORCHRUN}" \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m sts2.train.ppo \
  --preset v3_d384 \
  --character "${CHARACTER}" \
  --init-ckpt "${INIT_CKPT}" \
  --n-envs 128 --rollout-steps 128 --no-async-rollout \
  --microbatch-size 512 --ppo-epochs 2 \
  --optimizer muon --muon-lr-mult 1.0 \
  --bf16 --compile --cudagraph \
  --total-steps 4000000000 \
  --schedule-mode wsd \
  --batch-stages 131072 --batch-milestones 0 \
  --lr-stages "${LR}" --lr-milestones 0 \
  --cooldown-steps 1200000000 --min-lr 1e-6 --lr-warmup-updates 15 \
  --dense-reward-shaping --dense-reward-unlock-wr 0.0 \
  --alpha-mile-start 0.20 --alpha-mile-min 0.20 --alpha-mile-warmup-updates 0 \
  --ent-coef-macro "${ENT_M}" --ent-coef-combat "${ENT_C}" --ent-min-scale 0.33 \
  --aux-hp-coef 0.25 --priv-dropout 0.50 \
  --warmup-inject-start 0.0 --combat-practice-prob 0.50 \
  --lethal-assist-prob 0.50 --lethal-max-expansions 128 \
  --card-ban-prob 0.35 --card-ban-cards "${BAN_GROUPS}" --card-ban-stop-steps 2800000000 \
  --ema-decay 0.997 --eval-ema \
  --eval-every-updates 50 --eval-episodes 512 --eval-envs 16 --eval-seed 990001 \
  --save-every-updates 500 --log-every-updates 5 \
  --seed 3901 \
  --save-dir "${SAVE_DIR}" --resume auto \
  "$@"
