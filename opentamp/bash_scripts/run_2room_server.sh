#!/bin/bash
# Run a plan-only execution with the 2room environment configuration

# Set the config module
CONFIG_MODULE="opentamp.minimal_tamp.configs.2room_env_config_server"

# Run the main script with plan_only flag
python -m opentamp.minimal_tamp.main \
    --config $CONFIG_MODULE

