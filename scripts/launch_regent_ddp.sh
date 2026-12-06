#!/usr/bin/env bash
set -euo pipefail

# Distributed Regent A10 PPO + Lethal-Enhanced Critic training launcher (via torchrun).
# Configure distributed topology via NNODES, NPROC_PER_NODE, NODE_RANK, MASTER_ADDR, MASTER_PORT.
WORKDIR="${WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}"
TORCHRUN="${TORCHRUN:-torchrun}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29552}"

SAVE_DIR="${1:-logs/e2e_v31_regent_d384_lethal}"
EXTRA_ARGS="${2:-}"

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
  --character regent \
  --preset v3_d384 \
  --n-envs 128 --rollout-steps 128 --no-async-rollout \
  --microbatch-size 512 --ppo-epochs 2 \
  --optimizer muon --muon-lr-mult 1.0 \
  --bf16 --compile --cudagraph \
  --total-steps 10000000000 \
  --schedule-mode plateau \
  --batch-stages 32768,65536,131072 \
  --lr-stages 1e-4,5e-5,2.5e-5,1e-5 \
  --lr-warmup-updates 15 \
  --plateau-patience 8 --plateau-min-delta 0.005 --plateau-min-steps 1000000000 \
  --ent-coef-macro 0.015 --ent-coef-combat 0.003 --ent-min-scale 0.25 \
  --aux-hp-coef 0.25 --priv-dropout 0.50 \
  --combat-practice-prob 0.50 \
  --lethal-assist-prob 0.50 --lethal-max-expansions 128 \
  --eval-every-updates 50 --eval-episodes 512 --eval-envs 16 --eval-seed 990002 \
  --save-every-updates 200 --log-every-updates 5 \
  --seed 2001 \
  --save-dir "${SAVE_DIR}" --resume auto \
  ${EXTRA_ARGS}
