#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/nav2d_sf_hier_%j.out
#SBATCH --error=logs/nav2d_sf_hier_%j.err

# Activate conda env (sbatch starts with a clean shell)
source "${HOME}/.conda/etc/profile.d/conda.sh"
conda activate openPlanPoetry

PY="$(which python)"
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p logs
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
TRIAL_NAME="${TRIAL_NAME:-nav2d_sf_hierarchical_lstm_preemptable}_${TIMESTAMP}"
TRAIN_DIR="${TRAIN_DIR:-${ROOT}/train_dir_sf_preemptable}"

BOTTOM_HIDDEN=256
TOP_HIDDEN=256
RNN_SIZE=$(( 2 * (BOTTOM_HIDDEN + TOP_HIDDEN) ))

echo "=== Slurm job info ==="
echo "Job ID:        ${SLURM_JOB_ID:-<not under slurm>}"
echo "Restart count: ${SLURM_RESTART_COUNT:-0}"
echo "Node:          $(hostname)"
echo "CPUs:          ${SLURM_CPUS_PER_TASK:-?}"
echo "GPUs:          ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi -L 2>/dev/null || true
echo "======================"

"$PY" -m opentamp.baselines.samplefactory_utils \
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
  --restart_behavior=resume \
  "$@"