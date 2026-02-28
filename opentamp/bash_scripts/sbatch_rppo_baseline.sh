#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=05:30:00
#SBATCH --output=logs/rppo_baseline_%j.out
#SBATCH --error=logs/rppo_baseline_%j.err

# Adjust for your cluster: --partition=, --account=, etc.

set -e
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

# Headless: no display on compute nodes
export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

mkdir -p logs
export PYTHONPATH="$ROOT:$PYTHONPATH"
export PATH="$ROOT/.venv/bin:$PATH"

# Uses run_rppo_baseline.sh config (Nav2DRoomsEnv8RoomProcUnseen, 5M steps, pixel_feat)
bash opentamp/bash_scripts/run_rppo_baseline.sh
