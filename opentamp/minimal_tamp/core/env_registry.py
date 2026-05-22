import importlib

# Registry for Environment Classes
# In a real app, this might be in a separate registry file
ENV_REGISTRY = {
    "tworoom": "opentamp.envs.floorplan_env_tworoom_new.FloorplanEnvTworoom",
    "oneroom": "opentamp.envs.floorplan_env_oneroom.FloorplanEnvOneroom",
    "fourroom": "opentamp.envs.floorplan_env_fourroom_new.FloorplanEnvFourroom",
    "test_spec": "opentamp.minimal_tamp.aux_test_newspec_domain.TestSpecGymEnv",
    "nav_2d": "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv8RoomProcUnseen",
    "nav_2d_wall_avoid": "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv8RoomProcUnseenWallAvoid",
    "nav_2d_3to6_wall_avoid": "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid",
    "nav_2d_6to12_wall_avoid": "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv6To12RoomProcUnseenWallAvoid",
    "nav_2d_3to6_4obs_wall_avoid": "opentamp.envs.nav_2d_rooms_env.Nav2DRoomsEnv3To6Room4ObsWallAvoid",
    "code": "opentamp.minimal_tamp.code_domain.code_env.CodeEnv",
}

PLAN_LOGIC_REGISTRY = {
    "simple_nav": "opentamp.minimal_tamp.custom_plan_logic.SimpleNavCustomPlanLogic",
    "simple_nav_tworoom": "opentamp.minimal_tamp.custom_plan_logic.SimpleNavCustomPlanLogicTwoRoom",
    "random_floorplan": "opentamp.minimal_tamp.custom_plan_logic.RandomFloorplanNavCustomPlanLogic",
    "test_spec": "opentamp.minimal_tamp.aux_test_newspec_domain.TestSpecCustomPlanLogic",
    "nav_2d": "opentamp.minimal_tamp.nav_2d_domain.Nav2DCustomPlanLogic",
    "nav_2d_belief": "opentamp.minimal_tamp.nav_2d_domain_belief.Nav2DBeliefCustomPlanLogic",
    "code": "opentamp.minimal_tamp.code_domain.CodeCustomPlanLogic",
}

ROLLOUT_LOGIC_REGISTRY = {
    "simple_nav_oneroom": "opentamp.minimal_tamp.custom_rollout_logic.SimpleNavCustomRolloutLogicOneRoom",
    "random_floorplan": "opentamp.minimal_tamp.custom_rollout_logic.RandomFloorplanNavCustomRolloutLogic",
    "test_spec": "opentamp.minimal_tamp.aux_test_newspec_domain.TestSpecCustomRolloutLogic",
    "nav_2d": "opentamp.minimal_tamp.nav_2d_domain.rollout_logic.Nav2DCustomRolloutLogic",
    "nav_2d_belief": "opentamp.minimal_tamp.nav_2d_domain_belief.rollout_logic.Nav2DBeliefCustomRolloutLogic",
    "code": "opentamp.minimal_tamp.code_domain.rollout_logic.CodeCustomRolloutLogic",
}

PLAN_CONTEXT_REGISTRY = {
    "grid_belief": "opentamp.minimal_tamp.configs.grid_env_config.get_plan_ctx",
    "newspec": "opentamp.minimal_tamp.env_registry.get_plan_ctx",
    "test_spec": "opentamp.minimal_tamp.aux_test_newspec_domain.get_plan_ctx",
    "nav_2d": "opentamp.minimal_tamp.nav_2d_domain.get_plan_ctx",
    "nav_2d_belief": "opentamp.minimal_tamp.nav_2d_domain_belief.get_plan_ctx",
    "code": "opentamp.minimal_tamp.code_domain.get_plan_ctx",
}
def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    from collections import OrderedDict
    from opentamp.minimal_tamp.env import NavEnv
    belief_dict = OrderedDict()
    x0_particles = env.get_state()[-10000:].reshape(5000, 2)
    belief_dict["rob"] = x0_particles
    device = "cpu"
    return NavEnv(x0=env.get_state(), belief_dict=belief_dict, trajectory=trajectory, model_save_path=model_save_path, acts=acts, config=config, model_locks=model_locks, device=device)

def load_class_from_registry(registry, type_name, registry_name="registry"):
    if type_name not in registry:
        raise ValueError(f"Unknown type: {type_name} in {registry_name}")
    module_path, class_name = registry[type_name].rsplit('.', 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)

def load_env_class(env_type: str):
    return load_class_from_registry(ENV_REGISTRY, env_type, "ENV_REGISTRY")


def get_env_kwargs(env_config):
    """Return kwargs to pass when creating env (e.g. img_size, obs_size)."""
    kwargs = {}
    if getattr(env_config, "env_type", "") == "code":
        try:
            from opentamp.minimal_tamp.code_domain.domain_config import CodeDomainConfig
            kwargs["config"] = CodeDomainConfig.load()
        except Exception:
            pass
        return kwargs
    if hasattr(env_config, "img_obs_size") and env_config.img_obs_size is not None:
        kwargs["obs_size"] = env_config.img_obs_size
    return kwargs

def load_plan_logic_class(logic_type: str):
    return load_class_from_registry(PLAN_LOGIC_REGISTRY, logic_type, "PLAN_LOGIC_REGISTRY")

def load_rollout_logic_class(logic_type: str):
    return load_class_from_registry(ROLLOUT_LOGIC_REGISTRY, logic_type, "ROLLOUT_LOGIC_REGISTRY")

def load_plan_context_method(context_type: str):
    return load_class_from_registry(PLAN_CONTEXT_REGISTRY, context_type, "PLAN_CONTEXT_REGISTRY")
