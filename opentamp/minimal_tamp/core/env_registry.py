import importlib

# Registry for Environment Classes
# In a real app, this might be in a separate registry file
ENV_REGISTRY = {
    "tworoom": "opentamp.envs.floorplan_env_tworoom_new.FloorplanEnvTworoom",
    "oneroom": "opentamp.envs.floorplan_env_oneroom.FloorplanEnvOneroom",
    "fourroom": "opentamp.envs.floorplan_env_fourroom_new.FloorplanEnvFourroom",
}

PLAN_LOGIC_REGISTRY = {
    "simple_nav": "opentamp.minimal_tamp.custom_plan_logic.SimpleNavCustomPlanLogic",
    "simple_nav_tworoom": "opentamp.minimal_tamp.custom_plan_logic.SimpleNavCustomPlanLogicTwoRoom",
    "random_floorplan": "opentamp.minimal_tamp.custom_plan_logic.RandomFloorplanNavCustomPlanLogic",
}

ROLLOUT_LOGIC_REGISTRY = {
    "simple_nav_oneroom": "opentamp.minimal_tamp.custom_rollout_logic.SimpleNavCustomRolloutLogicOneRoom",
    "random_floorplan": "opentamp.minimal_tamp.custom_rollout_logic.RandomFloorplanNavCustomRolloutLogic",
}

PLAN_CONTEXT_REGISTRY = {
    "grid_belief": "opentamp.minimal_tamp.configs.grid_env_config.get_plan_ctx",
}

def load_class_from_registry(registry, type_name, registry_name="registry"):
    if type_name not in registry:
        raise ValueError(f"Unknown type: {type_name} in {registry_name}")
    module_path, class_name = registry[type_name].rsplit('.', 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def load_env_class(env_type: str):
    return load_class_from_registry(ENV_REGISTRY, env_type, "ENV_REGISTRY")

def load_plan_logic_class(logic_type: str):
    return load_class_from_registry(PLAN_LOGIC_REGISTRY, logic_type, "PLAN_LOGIC_REGISTRY")

def load_rollout_logic_class(logic_type: str):
    return load_class_from_registry(ROLLOUT_LOGIC_REGISTRY, logic_type, "ROLLOUT_LOGIC_REGISTRY")

def load_plan_context_method(context_type: str):
    return load_class_from_registry(PLAN_CONTEXT_REGISTRY, context_type, "PLAN_CONTEXT_REGISTRY")
