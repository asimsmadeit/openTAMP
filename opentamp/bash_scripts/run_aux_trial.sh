#!/bin/bash
# Run aux loss trial: 10M timesteps, new pct_explored aux targets

set -e
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

source "$ROOT/.venv/bin/activate" 2>/dev/null || true
export PYTHONPATH="$ROOT:$PYTHONPATH"

TRIAL_NAME="${1:-aux_pct_explored_10M}"
NUM_TIMESTEPS="${2:-10000000}"

echo "Starting aux trial: $TRIAL_NAME ($NUM_TIMESTEPS timesteps)"
echo "Tensorboard: saved_baselines/$TRIAL_NAME/tensorboard_logs/"
echo ""

python -m opentamp.baselines.rppo_baseline \
    --trial_name "$TRIAL_NAME" \
    --env opentamp.envs.experimental_floorplan_env.FloorplanEnvWrapper \
    --num_envs 32 \
    --num_timesteps "$NUM_TIMESTEPS" \
    --num_episodes 20 \
    --aux \
    --aux_coef 0.1 \
    --save_dir saved_baselines

echo ""
echo "Done, results saved in saved_baselines/$TRIAL_NAME & tensorboard_logs/"
