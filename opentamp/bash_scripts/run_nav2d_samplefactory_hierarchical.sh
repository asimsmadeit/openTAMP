#!/usr/bin/env bash
# Sample Factory training: Nav2D hierarchical dual-LSTM with send flag gating.
#
# Usage:
#   ./opentamp/bash_scripts/run_nav2d_samplefactory_hierarchical.sh
#   TRIAL_NAME=my_run ./opentamp/bash_scripts/run_nav2d_samplefactory_hierarchical.sh --train_for_env_steps=100000

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"
export DISPLAY="${DISPLAY:-:0}"

TRIAL_NAME="${TRIAL_NAME:-nav2d_sf_hierarchical_lstm}"
TRAIN_DIR="${TRAIN_DIR:-${REPO_ROOT}/train_dir_sf}"

# Hierarchical dual-LSTM state layout:
#   rnn_size = 2 * (bottom_hidden + top_hidden)
#   = 2 * (256 + 256) = 1024
# (Stores h_bot, h_top, c_bot, c_top — see HierarchicalLSTMCore.forward.)
BOTTOM_HIDDEN=256
TOP_HIDDEN=256
RNN_SIZE=$(( 2 * (BOTTOM_HIDDEN + TOP_HIDDEN) ))

exec python -m opentamp.baselines.samplefactory_utils \
  --algo=PPO \
  --experiment="${TRIAL_NAME}" \
  --train_dir="${TRAIN_DIR}" \
  --env="${NAV2D_SF_ENV:-nav2d_rooms_sf_v1}" \
  --nav2d_env_class="${NAV2D_ENV_CLASS:-opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch}" \
  --hierarchical_lstm=True \
  --hierarchical_bottom_hidden="${BOTTOM_HIDDEN}" \
  --hierarchical_top_hidden="${TOP_HIDDEN}" \
  --rnn_size="${RNN_SIZE}" \
  --nav2d_tail_vec_dim=1 \
  "$@"