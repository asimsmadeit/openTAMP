#!/usr/bin/env bash
# Sample Factory training: Nav2D rooms env + PairImageBackbone (PairCNNBackboneDualPool) encoder.
# Analogue to RecurrentPPO on nav_2d_rooms: PPO + RNN core, continuous actions, dual-image obs.
#
# Requires: pip install sample-factory torch
#
# Usage:
#   ./opentamp/bash_scripts/run_nav2d_samplefactory_rppo.sh
#   TRIAL_NAME=my_run ./opentamp/bash_scripts/run_nav2d_samplefactory_rppo.sh --train_for_env_steps=100000

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"
export DISPLAY="${DISPLAY:-:0}"

TRIAL_NAME="${TRIAL_NAME:-nav2d_sf_rppo_pairbackbone}"
TRAIN_DIR="${TRAIN_DIR:-${REPO_ROOT}/train_dir_sf}"

exec python -m opentamp.baselines.samplefactory_utils \
  --algo=PPO \
  --experiment="${TRIAL_NAME}" \
  --train_dir="${TRAIN_DIR}" \
  --env="${NAV2D_SF_ENV:-nav2d_rooms_sf_v1}" \
  --nav2d_env_class="${NAV2D_ENV_CLASS:-opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch}" \
  "$@"
  

