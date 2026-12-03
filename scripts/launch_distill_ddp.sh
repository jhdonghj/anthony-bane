#!/usr/bin/env bash
set -euo pipefail

# Distributed Online Iterative MCTS Self-Distillation launcher (via torchrun).
# Configure distributed topology via NNODES, NPROC_PER_NODE, NODE_RANK, MASTER_ADDR, MASTER_PORT.
WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}"
TORCHRUN="${TORCHRUN:-torchrun}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29528}"

INIT_CKPT="${1:-logs/e2e_v31_d384/best.pt}"
SAVE_DIR="${2:-logs/e2e_v31_d384_mcts_distill}"
CHARACTER="${3:-ironclad}"
EXTRA_ARGS="${4:-}"

case "${CHARACTER}" in
  ironclad|silent|mixed) ;;
  *)
    echo "ERROR: Invalid CHARACTER='${CHARACTER}' (expected ironclad|silent|mixed)." >&2
    echo "Usage: $0 [INIT_CKPT] [SAVE_DIR] [CHARACTER=ironclad|silent|mixed] [EXTRA_ARGS]" >&2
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
  python/sts2/train/distill.py \
  --init-ckpt "${INIT_CKPT}" \
  --save-dir "${SAVE_DIR}" \
  --character "${CHARACTER}" \
  --n-envs 48 --rollout-steps 128 \
  --n-worlds 8 --sims-per-world 16 \
  --lr-start 2.0e-5 --lr-end 5.0e-6 \
  --ppo-epochs 2 --microbatch-size 512 \
  --resume auto \
  ${EXTRA_ARGS}
