#!/bin/bash
# Run the RPPO baseline with the FloorplanEnvThreeroom environment

# Set the trial name
TRIAL_NAME="init_RL_tworoom_server"

# Set the environment class
ENV_CLASS="opentamp.envs.floorplan_env_threeroom.FloorplanEnvThreeroom"

# Set the number of environments, timesteps, and episodes
NUM_ENVS=128
NUM_TIMESTEPS=5000000
NUM_EPISODES=20

# Create the save directory if it doesn't exist
SAVE_DIR="saved_baselines"
mkdir -p $SAVE_DIR

# Run the RPPO baseline
python -m opentamp.baselines.rppo_baseline \
    --trial_name $TRIAL_NAME \
    --save_dir $SAVE_DIR \
    --env $ENV_CLASS \
    --num_envs $NUM_ENVS \
    --num_timesteps $NUM_TIMESTEPS \
    --num_episodes $NUM_EPISODES \
    --display_metrics \
    --batch_size 64 \
    --lr 3e-4 \
    --ent_coef 0.01

echo "RPPO baseline training completed for trial: $TRIAL_NAME" 