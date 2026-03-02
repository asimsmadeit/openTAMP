#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=05:30:00
#SBATCH --array=0-2
#SBATCH --output=logs/aux_trial_%A_%a.out
#SBATCH --error=logs/aux_trial_%A_%a.err

set -e
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

export PYTHONPATH="$ROOT:$PYTHONPATH"

AUX_COEFS=(0.05 0.1 0.2)
COEF=${AUX_COEFS[$SLURM_ARRAY_TASK_ID]}

"$ROOT/.venv/bin/python" -m opentamp.baselines.rppo_baseline \
    --trial_name "aux_pct_explored_10M_coef${COEF}" \
    --env opentamp.envs.experimental_floorplan_env.FloorplanEnvWrapper \
    --num_envs 32 \
    --num_timesteps 10000000 \
    --checkpoint_interval 9999999 \
    --num_episodes 20 \
    --aux \
    --aux_coef "$COEF" \
    --save_dir saved_baselines
