#!/usr/bin/env bash
set -euo pipefail

# Distributed PPO training launcher (single- or multi-node via torchrun).
# Configure distributed topology via NNODES, NPROC_PER_NODE, NODE_RANK, MASTER_ADDR, MASTER_PORT.
WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}"
TORCHRUN="${TORCHRUN:-torchrun}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29518}"

SAVE_DIR="${1:-logs/e2e_v31_d384}"
CHARACTER="${2:-ironclad}"
EXTRA_ARGS="${3:-}"

case "${CHARACTER}" in
  ironclad|silent|mixed) ;;
  *)
    echo "ERROR: Invalid CHARACTER='${CHARACTER}' (expected ironclad|silent|mixed)." >&2
    echo "Usage: $0 [SAVE_DIR] [CHARACTER=ironclad|silent|mixed] [EXTRA_ARGS]" >&2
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
  python/sts2/train/ppo.py \
  --preset v3_d384 \
  --character "${CHARACTER}" \
  --n-envs 128 --rollout-steps 128 --no-async-rollout \
  --microbatch-size 512 --ppo-epochs 2 \
  --optimizer muon --muon-lr-mult 1.0 \
  --bf16 --compile --cudagraph \
  --total-steps 12000000000 \
  --schedule-mode wsd \
  --batch-stages 32768,65536,131072 \
  --batch-milestones 0,1000000000,2500000000 \
  --lr-stages 1e-4,5e-5,2.5e-5,1e-5 \
  --lr-milestones 0,2000000000,5000000000,8000000000 \
  --cooldown-steps 2000000000 --min-lr 1e-6 \
  --lr-warmup-updates 15 \
  --dense-reward-shaping --dense-reward-unlock-wr 0.25 \
  --alpha-mile-min 0.20 --alpha-mile-warmup-updates 20 \
  --ema-decay 0.998 --eval-ema \
  --ent-coef-macro 0.015 --ent-coef-combat 0.003 --ent-min-scale 0.25 \
  --aux-hp-coef 0.25 --priv-dropout 0.50 \
  --combat-practice-prob 0.50 \
  --eval-every-updates 50 --eval-episodes 256 --eval-envs 8 --eval-seed 990001 \
  --save-every-updates 200 --log-every-updates 5 \
  --seed 901 \
  --save-dir "${SAVE_DIR}" --resume auto \
  ${EXTRA_ARGS}
