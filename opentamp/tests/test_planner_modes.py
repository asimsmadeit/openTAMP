import os
import json
import numpy as np

from opentamp.minimal_tamp.rollout import produce_plan
from opentamp.minimal_tamp.configs.grid_env_config import get_config


def _sample_particles_two_modes(n: int, mean_a, mean_b, std: float, rng: np.random.Generator):
    half = n // 2
    rem = n - half
    a = rng.normal(loc=np.asarray(mean_a, dtype=float), scale=std, size=(half, 2))
    b = rng.normal(loc=np.asarray(mean_b, dtype=float), scale=std, size=(rem, 2))
    return np.vstack([a, b]).astype(np.float32)


def _sample_particles_two_modes_with_open_world(n_modes_total: int, mean_a, mean_b, std: float, rng: np.random.Generator):
    half = n_modes_total // 2
    mode_particles = _sample_particles_two_modes(half, mean_a, mean_b, std, rng)
    open_world_particles = np.full((half, 2), [-10.0, -10.0])
    return np.vstack([mode_particles, open_world_particles]).astype(np.float32)


def _build_x0(position, target, midpoint, particles, seen_mask):
    # Compose state vector expected by FloorplanEnvTworoom.reset_to_state
    # Layout: [pos(2), target(2), midpoint(2), 16 seen_explore floats, 5000 seen_mask, particles(5000x2)]
    position = np.asarray(position, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    midpoint = np.asarray(midpoint, dtype=np.float32)
    particles = np.asarray(particles, dtype=np.float32)
    assert particles.shape == (5000, 2)
    seen_mask = np.asarray(seen_mask, dtype=np.float32)
    assert seen_mask.shape == (5000,)
    seen_explore = np.zeros((16,), dtype=np.float32)
    head = np.concatenate([position, target, midpoint, seen_explore]).astype(np.float32)
    tail = np.concatenate([seen_mask, particles.flatten().astype(np.float32)])
    return np.concatenate([head, tail]).astype(np.float32)


def _abs_path(rel_path: str) -> str:
    base = os.path.dirname(os.path.dirname(__file__))  # .../opentamp
    return os.path.join(base, rel_path)


def _ensure_weights_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _load_acts(acts_file):
    with open(_abs_path(acts_file), 'r') as f:
        acts_data = json.load(f)
    return list(acts_data.keys())


def _plan_for_x0(env, config, x0, label, trajectory=None):
    # Reset env to x0 and run the planner like in PlanServer
    init_obs = env.reset_to_state(x0)
    pln_ctx = config['pln_ctx_method'](
        env,
        trajectory=trajectory,
        model_save_path=os.path.join('experiment_logs', 'tmp_test', 'weights'),
        acts=_load_acts(config['acts_file']),
        config=config,
        model_locks=None,
    )

    # Ensure model save dir exists
    _ensure_weights_dir(os.path.join('experiment_logs', 'tmp_test', 'weights'))

    acts = _load_acts(config['acts_file'])
    domain_file = _abs_path(config['domain_file'])
    acts_file = _abs_path(config['acts_file'])
    problem_file = _abs_path(config['problem_file'])
    plan, pln_ctx, samples, frames = produce_plan(
        domain_file,
        acts_file,
        problem_file,
        acts,
        config['custom_plan_logic_cls'](),
        config['custom_rollout_logic_cls'](),
        env,
        pln_ctx,
        init_obs,
        label=label,
        recur_hl=config.get('recur_hl', False),
        separate_hl_param=config.get('separate_hl_param', False),
        plan_lock=None,
    )
    return plan, pln_ctx, samples, frames


def _make_seen_mask_for_mode(particles, mode_center, radius=0.75):
    d = np.linalg.norm(particles - np.asarray(mode_center, dtype=float), axis=1)
    mask = (d < radius)
    return mask.astype(np.float32)


def test_plan_modes_scenario_unseen_with_guidance_modes_33_77():
    rng = np.random.default_rng(46)
    config = get_config()
    env = config['sim_cls']()

    # Fully unseen: 50% modes at [3,3] and [7,7], 50% at [-10,-10]
    particles = _sample_particles_two_modes_with_open_world(5000, [3.0, 3.0], [7.0, 7.0], 0.25, rng)
    seen_mask = np.zeros((5000,), dtype=np.float32)

    # Build x0 with specified initial, midpoint, target
    x0 = _build_x0(
        position=[3.0, 6.0],
        target=[7.0, 7.0],
        midpoint=[4.0, 4.0],
        particles=particles,
        seen_mask=seen_mask,
    )

    # Construct trajectory guidance
    # Earliest event observation with HL guidance to navigate_to_vantage_and_observe
    earliest_event_observation = {
        'hl_action_name': 'navigate_to_vantage_and_observe',
        'hl_param_pred': np.array([2.0, 1.0], dtype=np.float32),
    }
    # Mock inputs_for_earliest_fail_event: 'hl' list of 10 arrays (3*64*64 + 6) dims
    hl_dim = 2 * 3 * 64 * 64 + 6
    inputs_for_earliest_fail_event = {
        'hl': np.array([rng.standard_normal(hl_dim).astype(np.float32) for _ in range(10)])
    }
    trajectory = {
        'earliest_event_observation': earliest_event_observation,
        'inputs_for_earliest_fail_event': inputs_for_earliest_fail_event,
    }

    plan, pln_ctx, samples, frames = _plan_for_x0(env, config, x0, label='scenario_unseen_guided_modes_33_77', trajectory=trajectory)
    breakpoint()


def test_plan_modes_scenario_unseen_target_at_11_2():
    rng = np.random.default_rng(42)
    config = get_config()
    env = config['sim_cls']()

    # Particles: two modes at [3.,7.] and [11.,2.], std=0.25
    # Sample 2500 particles from the two modes and 2500 at [-10, -10] for open world
    mode_particles = _sample_particles_two_modes(2500, [3.0, 7.0], [11.0, 2.0], 0.25, rng)
    open_world_particles = np.full((2500, 2), [-10.0, -10.0])
    particles = np.vstack([mode_particles, open_world_particles])
    seen_mask = np.zeros((5000,), dtype=np.float32)  # no particles seen yet

    x0 = _build_x0(
        position=[4.0, 4.0],
        target=[11.0, 2.0],
        midpoint=[6.0, 7.0],
        particles=particles,
        seen_mask=seen_mask,
    )

    plan, pln_ctx, samples, frames = _plan_for_x0(env, config, x0, label='scenario_unseen_target_at_11_2')
    breakpoint()


def test_plan_modes_scenario_seen_3_7_target_at_11_2():
    rng = np.random.default_rng(43)
    config = get_config()
    env = config['sim_cls']()

    # Sample 2500 particles from the two modes and 2500 at [-10, -10] for open world
    mode_particles = _sample_particles_two_modes(2500, [3.0, 7.0], [11.0, 2.0], 0.25, rng)
    open_world_particles = np.full((2500, 2), [-10.0, -10.0])
    particles = np.vstack([mode_particles, open_world_particles])
    # Mark particles near [3.,7.] as seen; leave [11.,2.] and open-world sentinels unseen
    seen_mask = _make_seen_mask_for_mode(particles, [3.0, 7.0], radius=1.5)

    x0 = _build_x0(
        position=[4.0, 4.0],
        target=[11.0, 2.0],
        midpoint=[6.0, 7.0],
        particles=particles,
        seen_mask=seen_mask,
    )

    plan, pln_ctx, samples, frames = _plan_for_x0(env, config, x0, label='scenario_seen_3_7_target_at_11_2')
    breakpoint()


def test_plan_modes_scenario_unseen_target_open_world():
    rng = np.random.default_rng(44)
    config = get_config()
    env = config['sim_cls']()

    # Sample 2500 particles from the two modes and 2500 at [-10, -10] for open world
    particles = _sample_particles_two_modes_with_open_world(5000, [3.0, 7.0], [11.0, 2.0], 0.25, rng)
    seen_mask = np.zeros((5000,), dtype=np.float32)

    x0 = _build_x0(
        position=[4.0, 4.0],
        target=[-10.0, -10.0],
        midpoint=[6.0, 7.0],
        particles=particles,
        seen_mask=seen_mask,
    )

    plan, pln_ctx, samples, frames = _plan_for_x0(env, config, x0, label='scenario_unseen_target_open_world')
    breakpoint()


def test_plan_modes_scenario_seen_3_7_target_open_world():
    rng = np.random.default_rng(45)
    config = get_config()
    env = config['sim_cls']()

    # Sample 2500 particles from the two modes and 2500 at [-10, -10] for open world
    particles = _sample_particles_two_modes_with_open_world(5000, [3.0, 7.0], [11.0, 2.0], 0.25, rng)
    seen_mask = _make_seen_mask_for_mode(particles, [3.0, 7.0], radius=1.5)

    x0 = _build_x0(
        position=[4.0, 4.0],
        target=[-10.0, -10.0],
        midpoint=[6.0, 7.0],
        particles=particles,
        seen_mask=seen_mask,
    )

    plan, pln_ctx, samples, frames = _plan_for_x0(env, config, x0, label='scenario_seen_3_7_target_open_world')
    breakpoint()


if __name__ == '__main__':
    test_plan_modes_scenario_unseen_with_guidance_modes_33_77()