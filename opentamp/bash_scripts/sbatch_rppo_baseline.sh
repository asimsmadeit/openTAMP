#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=05:30:00

# Adjust for your cluster: --partition=, --account=, etc.

set -e
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

mkdir -p logs
source "$ROOT/.venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$ROOT:$PYTHONPATH"

# Uses run_rppo_baseline.sh config (FloorplanEnvOneroom, 5M steps, pixel_feat)
bash opentamp/bash_scripts/run_rppo_baseline.sh
