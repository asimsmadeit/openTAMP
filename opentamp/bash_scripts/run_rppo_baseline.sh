#!/bin/bash
# Run the RPPO baseline with the FloorplanEnvThreeroom environment
#!/bin/bash
# Run the RPPO baseline with the FloorplanEnvThreeroom environment

# Set the environment class
ENV_CLASS="opentamp.envs.floorplan_env_oneroom.FloorplanEnvOneroom"

# Set the number of environments, timesteps, and episodes
NUM_ENVS=64
NUM_TIMESTEPS=5000000
NUM_EPISODES=20

# Create the save directory if it doesn't exist
# Number of trials to run
NUM_TRIALS=1

for i in $(seq 1 $NUM_TRIALS); do
    # Set the trial name with index
    TRIAL_NAME="oneroom_skipconnect_networktest_${i}"
    
    echo "Starting trial $i of $NUM_TRIALS: $TRIAL_NAME"
    
    # Run the RPPO baseline
    python -m opentamp.baselines.rppo_baseline \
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
    
    echo "RL baseline training completed for trial: $TRIAL_NAME"
    echo "-------------------------------------------"
    
    # Optional: add a short delay between runs
    sleep 2
done

echo "All $NUM_TRIALS RL baseline trials completed"
