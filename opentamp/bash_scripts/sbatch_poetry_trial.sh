#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=512G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=05:30:00
#SBATCH --output=logs/nav2d_waypoint_%j.out
#SBATCH --error=logs/nav2d_waypoint_%j.err

# Adjust for your cluster: --partition=, --account=, etc.

set -e
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"

# Headless: no display on compute nodes
export SDL_VIDEODRIVER=dummy
export DISPLAY=""
export MPLBACKEND=Agg
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp}"

export PYTHONPATH="$ROOT:$PYTHONPATH"

mkdir -p logs

ENV_CLASS="opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv8RoomProcUnseenWaypoint"
NUM_ENVS=64
NUM_TIMESTEPS=5000000
NUM_EPISODES=20
NUM_TRIALS=1

for i in $(seq 1 $NUM_TRIALS); do
    TRIAL_NAME="nav2d_8room_waypoint_${i}"
    echo "Starting trial $i of $NUM_TRIALS: $TRIAL_NAME"

    poetry run python -m opentamp.baselines.rppo_baseline \
        --trial_name $TRIAL_NAME \
        --env $ENV_CLASS \
        --num_envs $NUM_ENVS \
        --num_timesteps $NUM_TIMESTEPS \
        --num_episodes $NUM_EPISODES \
        --policy FeedforwardMlpLSTMPolicy \
        --display_metrics \
        --batch_size 8192 \
        --n_epochs 2 \
        --n_steps 512 \
        --lr 1e-3 \
        --ent_coef 0.01 \
        --pixel_feat

    echo "Completed trial $i: $TRIAL_NAME"
    echo "-------------------------------------------"
    sleep 2
done

echo "All $NUM_TRIALS trials completed"