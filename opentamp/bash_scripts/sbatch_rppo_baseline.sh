#!/bin/bash
#SBATCH --job-name=rppo_baseline
#SBATCH --output=logs/rppo_baseline_%j.out
#SBATCH --error=logs/rppo_baseline_%j.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8

# Adjust for your cluster: --partition=, --account=, etc.

set -e
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

mkdir -p logs
source "$ROOT/.venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$ROOT:$PYTHONPATH"

# Uses run_rppo_baseline.sh config (FloorplanEnvOneroom, 5M steps, pixel_feat)
bash opentamp/bash_scripts/run_rppo_baseline.sh
