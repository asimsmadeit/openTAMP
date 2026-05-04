"""
Planning domain for nav_2d with belief over target location (searching problem).
PlanContext has belief from env particles; ml_targ is best guess from belief.
Uses Nav2DRoomsEnv.ml_targ_from_belief as single source of truth for ML target computation.
"""
import numpy as np

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv, _rect_contains_point
from opentamp.minimal_tamp.nav_2d_domain.plan_logic import (
    Nav2DCustomPlanLogic,
    _parse_rooms_doors_from_state,
    _point_to_room_name,
    apply_door_blocked_on_nav_failure,
)

# Match Nav2DRoomsEnv default view_range for same-room + radius visibility.
VIEW_RANGE = 2.0
CERTAINTY_GRID_SIZE = 0.25


def _in_same_room_points(p1, p2, rooms):
    """Match Nav2DRoomsEnv._in_same_room: both points inside the same room rectangle."""
    if not rooms:
        return True
    p1 = np.asarray(p1, dtype=np.float64).flatten()
    p2 = np.asarray(p2, dtype=np.float64).flatten()
    for room in rooms:
        if _rect_contains_point(room, p1) and _rect_contains_point(room, p2):
            return True
    return False


def _target_observable_from_robot(robot_pos, target_pos, rooms, view_range):
    """Match Nav2DRoomsEnv._point_in_view_from (target): same room and within view_range."""
    robot_pos = np.asarray(robot_pos, dtype=np.float64).flatten()
    target_pos = np.asarray(target_pos, dtype=np.float64).flatten()
    if not _in_same_room_points(robot_pos, target_pos, rooms):
        return False
    return float(np.linalg.norm(robot_pos - target_pos)) <= float(view_range)


def _same_room_mask_robot_particles(robot_pos, particles, rooms):
    """(n,) bool: particle i in same room as robot. If rooms is empty, all True."""
    if not rooms:
        return np.ones(len(particles), dtype=bool)
    robot_pos = np.asarray(robot_pos, dtype=np.float64).flatten()
    particles = np.asarray(particles, dtype=np.float64)
    n = len(particles)
    out = np.zeros(n, dtype=bool)
    for room in rooms:
        if not _rect_contains_point(room, robot_pos):
            continue
        for i in range(n):
            if _rect_contains_point(room, particles[i]):
                out[i] = True
    return out


def _visited_room_indices_from_prior(prior_particles, is_visited, rooms):
    """Return room indices treated as visited: unvisited share in that room is < 1%."""
    if prior_particles is None or is_visited is None or len(prior_particles) != len(is_visited) or not rooms:
        return None
    prior_particles = np.asarray(prior_particles, dtype=np.float64)
    is_vis = np.asarray(is_visited, dtype=bool)
    n = len(prior_particles)
    visited = set()
    for ri, room in enumerate(rooms):
        idx = [i for i in range(n) if _rect_contains_point(room, prior_particles[i])]
        if not idx:
            continue
        n_unvis = sum(1 for i in idx if not is_vis[i])
        if (n_unvis / len(idx)) < 0.01:
            visited.add(ri)
    return visited


def _map_diagonal_from_state(state):
    """Diagonal extent of the map from rooms in state."""
    _, rooms, _, _ = _parse_rooms_doors_from_state(state)
    if not rooms:
        return 1.0
    all_lo = np.min([r[0] for r in rooms], axis=0)
    all_hi = np.max([r[1] for r in rooms], axis=0)
    return float(np.linalg.norm(np.array(all_hi) - np.array(all_lo)))


def _prior_layout_from_state(state):
    """Return (map_end, n_prior, particle_dim, prior_end) for 2D or 3D particle state."""
    state = np.asarray(state, dtype=np.float64)
    pose_len, rooms, _, _ = _parse_rooms_doors_from_state(state)
    if len(state) < pose_len + 2 or not rooms:
        return None
    n_rooms = int(state[pose_len])
    n_doors = int(state[pose_len + 1])
    map_end = pose_len + 2 + n_rooms * 4 + n_doors * 4
    if len(state) < map_end + 1:
        return None
    n_prior = int(state[map_end])
    if n_prior <= 0:
        return None

    for particle_dim in (3, 2):
        prior_len = 1 + n_prior * particle_dim + n_prior
        prior_end = map_end + prior_len
        if len(state) < prior_end:
            continue
        is_visited_start = map_end + 1 + n_prior * particle_dim
        is_visited_flat = state[is_visited_start:prior_end]
        if len(is_visited_flat) != n_prior:
            continue
        if not np.all((is_visited_flat >= -1e-6) & (is_visited_flat <= 1.0 + 1e-6)):
            continue
        return map_end, n_prior, particle_dim, prior_end
    return None


def _possible_layout_from_state(state):
    """Return (possible_start, n_possible, possible_end) after the prior block."""
    state = np.asarray(state, dtype=np.float64)
    prior_layout = _prior_layout_from_state(state)
    if prior_layout is None:
        return None
    possible_start = prior_layout[3]
    if len(state) < possible_start + 1:
        return None
    n_possible = int(state[possible_start])
    possible_len = 1 + n_possible * 2
    possible_end = possible_start + possible_len
    if n_possible <= 0 or len(state) < possible_end:
        return None
    return possible_start, n_possible, possible_end


def _visible_layout_from_state(state):
    """Return (visible_start, n_visible, visible_end) for colored visible locations."""
    state = np.asarray(state, dtype=np.float64)
    possible_layout = _possible_layout_from_state(state)
    if possible_layout is None:
        return None
    visible_start = possible_layout[2]
    if len(state) < visible_start + 1:
        return None
    n_visible = int(state[visible_start])
    visible_len = 1 + n_visible * 2 + 1
    visible_end = visible_start + visible_len
    if n_visible <= 0 or len(state) < visible_end:
        return None
    color_idx = int(state[visible_start + 1 + n_visible * 2])
    if not (0 <= color_idx < n_visible):
        return None
    return visible_start, n_visible, visible_end


def _extract_visible_locations_from_state(state):
    """Extract colored visible target locations as a list of (x, y)."""
    state = np.asarray(state, dtype=np.float64)
    layout = _visible_layout_from_state(state)
    if layout is None:
        return None
    visible_start, n_visible, _ = layout
    visible_flat = state[visible_start + 1 : visible_start + 1 + n_visible * 2]
    return [
        np.array([visible_flat[i * 2], visible_flat[i * 2 + 1]], dtype=np.float64)
        for i in range(n_visible)
    ]


def _extract_target_color_idx_from_state(state):
    """Extract the hidden target's color index, if serialized by the Gym env."""
    state = np.asarray(state, dtype=np.float64)
    layout = _visible_layout_from_state(state)
    if layout is None:
        return None
    visible_start, n_visible, _ = layout
    return int(state[visible_start + 1 + n_visible * 2])


def _hidden_target_from_state(state):
    """Hidden target coordinate used for exploration."""
    state = np.asarray(state, dtype=np.float64)
    return state[2:4].copy() if len(state) >= 4 else None


def _true_visible_target_from_state(state):
    """The visible location matching the hidden target's color."""
    state = np.asarray(state, dtype=np.float64)
    pose_len, _, _, _ = _parse_rooms_doors_from_state(state)
    if pose_len >= 6 and len(state) >= 6:
        return state[4:6].copy()
    visible_locations = _extract_visible_locations_from_state(state)
    color_idx = _extract_target_color_idx_from_state(state)
    if visible_locations is None or color_idx is None:
        return None
    if 0 <= color_idx < len(visible_locations):
        return visible_locations[color_idx].copy()
    return None


def _set_plan_target_value(plan, value):
    """Set the single symbolic Target object's numeric value across its full horizon."""
    if plan is None or "ml_targ" not in plan.params or value is None:
        return
    value = np.asarray(value, dtype=np.float64).flatten()[:2]
    targ = plan.params["ml_targ"]
    if not hasattr(targ, "value") or not hasattr(targ, "color_loc"):
        return
    if targ.value.ndim == 1:
        targ.value[:] = value
    else:
        targ.value[:, :] = value.reshape(2, 1)
    
def _set_plan_target_color_loc_value(plan, value):
    """Set the single symbolic Target object's numeric color location across its full horizon."""
    if plan is None or "ml_targ" not in plan.params or value is None:
        return
    value = np.asarray(value, dtype=np.float64).flatten()[:2]
    targ = plan.params["ml_targ"]
    if not hasattr(targ, "color_loc") or targ.color_loc.ndim == 1:
        return
    if targ.color_loc.ndim == 1:
        targ.color_loc[:] = value
    else:
        targ.color_loc[:, :] = value.reshape(2, 1)


def _belief_is_certain(belief):
    """True when the belief has collapsed enough to reveal the target color."""
    if belief is None or len(belief) == 0:
        return False
    belief = np.asarray(belief, dtype=np.float64)
    return (
        float(np.max(belief[:, 0]) - np.min(belief[:, 0])) <= CERTAINTY_GRID_SIZE
        and float(np.max(belief[:, 1]) - np.min(belief[:, 1])) <= CERTAINTY_GRID_SIZE
        and float(np.max(belief[:, 2]) - np.min(belief[:, 2])) <= CERTAINTY_GRID_SIZE
        and float(np.linalg.norm(belief[:, 3] - belief[:, 3])) <= CERTAINTY_GRID_SIZE
    )


def _belief_color_locs_for_possible_targ(belief, pln_ctx=None):
    """Return per-particle color-location xy when the belief encodes it."""
    belief = np.asarray(belief, dtype=np.float64)
    if belief.ndim == 1:
        belief = belief.reshape(1, -1)
    if belief.shape[1] >= 4:
        return belief[:, 2:4]
    if pln_ctx is not None and getattr(pln_ctx, "belief_visible_loc_xy", None) is not None:
        color_locs = np.asarray(pln_ctx.belief_visible_loc_xy, dtype=np.float64)
        if color_locs.ndim == 2 and len(color_locs) == len(belief) and color_locs.shape[1] >= 2:
            return color_locs[:, :2]
    visible_locations = getattr(pln_ctx, "visible_locations", None) if pln_ctx is not None else None
    if belief.shape[1] >= 3 and visible_locations:
        locs = np.asarray(visible_locations, dtype=np.float64)
        if locs.ndim == 2 and len(locs) > 0 and locs.shape[1] >= 2:
            idxs = np.rint(belief[:, 2]).astype(int) % len(locs)
            return locs[idxs, :2]
    return None


def _symbolic_target_known_for_planning(state, belief, robot_xy=None):
    """True when the planner should treat the hidden target as known (not search from scratch).

    Matches env semantics: all prior particles visited, belief collapsed to a grid cell, or the
    robot currently observes the true hidden target (same room + view range) — e.g. after
    reset_to_state when is_visited flags lag behind what the observation already implies.

    robot_xy: optional (2,) pose for the visibility check only; default uses state[:2].
    Use the plan robot pose at the failure timestep when pln_ctx.state[:2] may be stale.
    """
    state = np.asarray(state, dtype=np.float64)
    if len(state) < 4:
        return False
    is_visited = _extract_prior_is_visited_from_state(state)
    if is_visited is not None and len(is_visited) > 0 and all(is_visited):
        return True
    if belief is not None and _belief_is_certain(np.asarray(belief, dtype=np.float64)):
        return True
    _, rooms, _, _ = _parse_rooms_doors_from_state(state)
    if rooms:
        if robot_xy is not None:
            rp = np.asarray(robot_xy, dtype=np.float64).flatten()[:2]
        else:
            rp = state[:2].astype(np.float64).flatten()[:2]
        ht = state[2:4].astype(np.float64).flatten()[:2]
        if _target_observable_from_robot(rp, ht, rooms, VIEW_RANGE):
            return True
    return False


def _collapse_belief_to_true_hypothesis(belief, state):
    """Replace each particle with the true hidden pose (+ visible/color columns when present)."""
    belief = np.asarray(belief, dtype=np.float64)
    if belief.ndim == 1:
        belief = belief.reshape(1, -1)
    state = np.asarray(state, dtype=np.float64)
    if len(belief) == 0 or len(state) < 4:
        return belief
    n, d = belief.shape
    true_xy = state[2:4].astype(np.float64).flatten()[:2]
    vis_xy = _true_visible_target_from_state(state)
    if vis_xy is None and len(state) >= 6:
        vis_xy = state[4:6].copy()
    if d >= 4:
        if vis_xy is not None:
            v = np.asarray(vis_xy, dtype=np.float64).flatten()[:2]
        else:
            v = true_xy
        row = np.concatenate([true_xy, v])
        return np.tile(row, (n, 1))
    if d == 3:
        cidx = _extract_target_color_idx_from_state(state)
        if cidx is None:
            cidx = int(np.rint(belief[0, 2])) if n else 0
        row = np.array([true_xy[0], true_xy[1], float(cidx)], dtype=np.float64)
        return np.tile(row, (n, 1))
    return np.tile(true_xy.reshape(1, 2), (n, 1))


def _possible_targ_from_belief(belief, target_xy, color_xy, pln_ctx=None, radius=0.5, min_frac=0.01):
    """True if enough belief mass supports both ml_targ xy and color-location xy."""
    if belief is None or len(belief) == 0:
        return False
    belief = np.asarray(belief, dtype=np.float64)
    if belief.ndim == 1:
        belief = belief.reshape(1, -1)
    if belief.shape[1] < 2:
        return False
    color_locs = _belief_color_locs_for_possible_targ(belief, pln_ctx)
    if color_locs is None:
        return False
    target_xy = np.asarray(target_xy, dtype=np.float64).ravel()[:2]
    color_xy = np.asarray(color_xy, dtype=np.float64).ravel()[:2]
    loc_close = np.linalg.norm(belief[:, :2] - target_xy, axis=1) <= radius
    color_close = np.linalg.norm(color_locs - color_xy, axis=1) <= radius
    return (float(np.sum(loc_close & color_close)) / float(len(belief))) >= min_frac


def _belief_rows_match_state_prior(belief, state):
    """True only when belief is the full prior block from state (row i matches particle i)."""
    prior_full = _extract_full_prior_particles_from_state(state)
    if prior_full is None or belief is None:
        return False
    belief = np.asarray(belief, dtype=np.float64)
    if belief.shape != prior_full.shape:
        return False
    return np.allclose(belief, prior_full)


def _ml_targ_from_belief_via_env(belief, robot_pos, state, last_move=None):
    """Call Nav2DRoomsEnv.ml_targ_from_belief with parsed state. Plan_logic entry point."""
    _, rooms, doors, door_connections = _parse_rooms_doors_from_state(state)
    map_diag = _map_diagonal_from_state(state)
    prior_full = _extract_full_prior_particles_from_state(state)
    is_visited = _extract_prior_is_visited_from_state(state)
    visited_room_indices = (
        _visited_room_indices_from_prior(prior_full, is_visited, rooms) if rooms and prior_full is not None else None
    )
    possible_locations = _extract_possible_locations_from_state(state)
    robot_xy = np.asarray(robot_pos, dtype=np.float64).flatten()[:2]
    geom_seen = (
        len(state) >= 4
        and bool(rooms)
        and _target_observable_from_robot(robot_xy, state[2:4], rooms, VIEW_RANGE)
    )
    target_seen = (
        (is_visited is not None and len(is_visited) > 0 and all(is_visited))
        or _belief_is_certain(belief)
        or geom_seen
    )
    if target_seen:
        possible_locations = None
    true_target = state[2:4].copy() if len(state) >= 4 else None
    # When the target is treated as known, do not skip particles via prior_is_visited (often all
    # True after resets while belief still encodes search), or ml_targ_from_belief yields no candidates.
    prior_is_visited = None
    if (
        not target_seen
        and is_visited is not None
        and belief is not None
        and len(is_visited) == len(belief)
        and _belief_rows_match_state_prior(belief, state)
    ):
        prior_is_visited = is_visited
    visible_locs = _extract_visible_locations_from_state(state)
    return Nav2DRoomsEnv.ml_targ_from_belief(
        belief, robot_pos, rooms, doors, door_connections, map_diag, last_move,
        visited_room_indices=visited_room_indices,
        possible_locations=possible_locations,
        target_seen=target_seen,
        true_target=true_target,
        prior_is_visited=prior_is_visited,
        visible_locations=visible_locs,
    )


def _extract_full_prior_particles_from_state(state):
    """Full prior particle array (n_prior, particle_dim) from state; None if missing."""
    state = np.asarray(state, dtype=np.float64)
    _, rooms, _, _ = _parse_rooms_doors_from_state(state)
    if not rooms:
        return None
    prior_layout = _prior_layout_from_state(state)
    if prior_layout is None:
        return None
    map_end, n_prior, particle_dim, _ = prior_layout
    prior_flat = state[map_end + 1 : map_end + 1 + n_prior * particle_dim]
    return prior_flat.reshape(n_prior, particle_dim).copy()


def _extract_belief_from_state(state, rng=None):
    """Prior particles for planning: same count as env, drawn from unseen particles when any exist.

    Rows no longer align with ``is_visited`` indices after subsampling; callers that need the full
    prior + flags should use ``_extract_full_prior_particles_from_state`` and
    ``_extract_prior_is_visited_from_state``.
    """
    rng = rng or np.random.default_rng()
    prior_full = _extract_full_prior_particles_from_state(state)
    if prior_full is None:
        return None
    n_prior = len(prior_full)
    is_visited = _extract_prior_is_visited_from_state(state)
    if is_visited is None or len(is_visited) != n_prior:
        return prior_full.copy()
    unseen_mask = np.array([not v for v in is_visited], dtype=bool)
    unseen = prior_full[unseen_mask]
    if len(unseen) == 0:
        return prior_full.copy()
    idx = rng.integers(0, len(unseen), size=n_prior)
    return unseen[idx].copy()


def _extract_prior_is_visited_from_state(state):
    """Extract is_visited flags for prior particles from full nav_2d state.
    Returns list of bool (True=visited) or None if not present."""
    state = np.asarray(state, dtype=np.float64)
    prior_layout = _prior_layout_from_state(state)
    if prior_layout is None:
        return None
    map_end, n_prior, particle_dim, prior_end = prior_layout
    is_visited_flat = state[map_end + 1 + n_prior * particle_dim : prior_end]
    return [bool(v > 0.5) for v in is_visited_flat]


def _extract_possible_locations_from_state(state):
    """Extract possible target locations from full nav_2d state (when unseen_targ).
    Returns list of (x,y) or None if not present."""
    state = np.asarray(state, dtype=np.float64)
    pose_len, rooms, _, _ = _parse_rooms_doors_from_state(state)
    if len(state) < pose_len + 2 or not rooms:
        return None
    possible_layout = _possible_layout_from_state(state)
    if possible_layout is None:
        return None
    possible_start, n_possible, _ = possible_layout
    possible_flat = state[possible_start + 1 : possible_start + 1 + n_possible * 2]
    return [(float(possible_flat[i * 2]), float(possible_flat[i * 2 + 1])) for i in range(n_possible)]


class Nav2DBeliefPlnCtx:
    """Planning context with belief: state, belief particles, true_target (state[2:4])."""

    def __init__(self, state, belief=None):
        self.state = np.array(state, dtype=np.float64)
        self.belief = belief if belief is not None else _extract_belief_from_state(state)
        if self.belief is None and len(self.state) >= 4:
            self.belief = np.array([self.state[2:4]], dtype=np.float64)
        self.true_target = self.state[2:4].copy() if len(self.state) >= 4 else None
        self.visible_locations = _extract_visible_locations_from_state(self.state)
        self.target_color_idx = _extract_target_color_idx_from_state(self.state)
        self.true_visible_target = _true_visible_target_from_state(self.state)
        # (n, 2): world xy of the visible goal for each belief row's color index; set in get_plan_ctx.
        self.belief_visible_loc_xy = None

    def get_state_inds(self):
        return {
            ("rob", "pose"): np.arange(2),
            ("ml_targ", "value"): np.arange(2, 4),
            ("ml_targ", "color_loc"): np.arange(4, 6),
        }


def _update_belief(belief, robot_pos, target_pos, rng=None, rooms=None, view_range=None, visible_target_pos=None):
    """Update belief; when observed, collapse to (true target, true visible target) if available."""
    if belief is None or len(belief) == 0:
        return belief
    rng = rng or np.random.default_rng()
    vr = float(view_range) if view_range is not None else float(VIEW_RANGE)
    robot_pos = np.asarray(robot_pos, dtype=np.float64).flatten()
    target_pos = np.asarray(target_pos, dtype=np.float64).flatten()
    belief = np.asarray(belief, dtype=np.float64)

    if _target_observable_from_robot(robot_pos, target_pos, rooms or [], vr):
        n = len(belief)
        if visible_target_pos is not None:
            visible_target_pos = np.asarray(visible_target_pos, dtype=np.float64).flatten()[:2]
            collapse_value = np.concatenate([target_pos[:2], visible_target_pos])
        else:
            collapse_value = target_pos[:2]
        new_belief = np.tile(collapse_value, (n, 1)).astype(np.float64)
    else:
        # Match env step: particle visible iff same room and dist_sq < view_range_sq
        view_range_sq = vr * vr
        same = _same_room_mask_robot_particles(robot_pos, belief, rooms or [])
        dists_sq = np.sum((belief[:, :2] - robot_pos) ** 2, axis=1)
        visible = same & (dists_sq < view_range_sq)
        far_mask = ~visible
        far_particles = belief[far_mask]
        if len(far_particles) == 0:
            far_particles = belief
        idx = rng.integers(0, len(far_particles), size=len(belief))
        new_belief = far_particles[idx].copy()

    return new_belief


def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None, rng=None):
    """Create Nav2DBeliefPlnCtx from env state with belief from prior particles."""
    state = env.get_state()
    belief = _extract_belief_from_state(state, rng=rng)
    visible_locs = _extract_visible_locations_from_state(state)
    belief_visible_loc_xy = None
    if (
        belief is not None
        and len(belief) > 0
        and belief.ndim == 2
        and belief.shape[1] >= 3
        and visible_locs
    ):
        k = len(visible_locs)
        cidx = (np.rint(belief[:, 2].astype(np.float64)).astype(int) % k)
        belief_visible_loc_xy = np.stack(
            [np.asarray(visible_locs[j], dtype=np.float64).reshape(-1)[:2] for j in cidx],
            axis=0,
        )
        belief = np.concatenate([belief[:, :2], belief_visible_loc_xy], axis=1) if belief_visible_loc_xy is not None else belief
    pln_ctx = Nav2DBeliefPlnCtx(state, belief)
    if belief_visible_loc_xy is not None:
        pln_ctx.belief_visible_loc_xy = belief_visible_loc_xy
    pln_ctx.unseen_targ = getattr(env, "unseen_targ", False)
    pln_ctx._doors_blocked = getattr(env, "_doors_blocked", set())
    if acts is not None:
        pln_ctx.acts = acts
    env.pln_ctx = pln_ctx
    return pln_ctx


class Nav2DBeliefCustomPlanLogic(Nav2DCustomPlanLogic):
    """Custom plan logic for nav_2d belief domain."""

    def __init__(self):
        super().__init__()
        self._rng = np.random.default_rng()

    def get_plan_ctx(self, env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
        return get_plan_ctx(env, trajectory, model_save_path, acts, config, model_locks, rng=self._rng)

    def populate_problem_file(self, problem_file, pln_ctx):
        """Set rob pose, ml_targ from belief (best guess or 0th particle for RobotAtCertainTarget), rooms/doors, predicates.
        Belief from state is already unseen-only subsample in ``_extract_belief_from_state`` / ``get_plan_ctx``."""
        state = np.asarray(pln_ctx.state, dtype=np.float64)
        if len(state) < 4:
            return
        _, rooms, _, _ = _parse_rooms_doors_from_state(state)

        sym_target_known = _symbolic_target_known_for_planning(
            state, getattr(pln_ctx, "belief", None)
        )
        # If the env state already implies the true target is known (e.g. robot sees it after
        # reset_to_state), propagate that into the symbolic problem: keep / collapse belief to the
        # true hypothesis instead of subsampling only "unseen" particles (which forces spurious search).
        if sym_target_known and hasattr(pln_ctx, "belief") and pln_ctx.belief is not None and len(pln_ctx.belief) > 0:
            pln_ctx.belief = _collapse_belief_to_true_hypothesis(pln_ctx.belief, state)

        goals = problem_file.get("goals", [])
        use_0th_particle = any(g.get("type") == "RobotAtCertainTarget" for g in goals)
        ml_targ_val = _ml_targ_from_belief_via_env(pln_ctx.belief, state[:2], state)
        if ml_targ_val is None:
            ml_targ_val = state[2:4].copy()
        mv = np.asarray(ml_targ_val, dtype=np.float64).ravel()
        if mv.size >= 4:
            val_xy, color_xy = mv[:2], mv[2:4]
        else:
            val_xy = mv[:2]
            color_xy = val_xy
        plan_attrs = {
            ("rob", "pose"): state[:2].tolist(),
            ("rob", "guess_act"): [0.0],
            ("ml_targ", "value"): val_xy.tolist(),
            ("ml_targ", "color_loc"): color_xy.tolist(),
        }

        for obj in problem_file.get("init_objs", []):
            for attr in ("pose", "guess_act", "value", "color_loc"):
                key = (obj["name"], attr)
                if key in plan_attrs:
                    obj[attr] = plan_attrs[key]

        _, _, doors, door_connections = _parse_rooms_doors_from_state(state)
        if not rooms:
            return

        init_objs = problem_file.setdefault("init_objs", [])
        init_objs[:] = [
            o
            for o in init_objs
            if o.get("type") not in ("Room", "Door", "VantagePoint", "Obstacle")
        ]
        preds = problem_file.setdefault("init_preds", [])
        preds[:] = [
            p
            for p in preds
            if p.get("type")
            not in (
                "DoorConnectsRooms",
                "DoorConnectsVantages",
                "RobotInRoom",
                "TargetInRoom",
                "TargetColorLocInRoom",
                "PossibleTarg",
                "CertainTargLoc",
                "TargetColorKnown",
                "VantageInRoom",
                "DoorIsBlocked",
                "SuccessfulObserve",
            )
        ]

        for i, room in enumerate(rooms):
            (x_lo, y_lo), (x_hi, y_hi) = room
            centroid = [(x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0]
            init_objs.append(
                {
                    "name": f"room{i + 1}",
                    "type": "Room",
                    "value": centroid,
                    "low_bound": [x_lo, y_lo],
                    "high_bound": [x_hi, y_hi],
                }
            )

        def _door_vantage_points(door):
            """Two points 1.0 from door center each side, 2.0 apart total."""
            (dx0, dy0), (dx1, dy1) = door
            cx = (dx0 + dx1) / 2.0
            cy = (dy0 + dy1) / 2.0
            half = 1.0
            if abs(dx1 - dx0) < 1e-8:
                return ([cx + half, cy], [cx - half, cy])
            return ([cx, cy + half], [cx, cy - half])

        for di, door in enumerate(doors):
            (dx0, dy0), (dx1, dy1) = door
            door_center = [(dx0 + dx1) / 2.0, (dy0 + dy1) / 2.0]
            vp_a, vp_b = _door_vantage_points(door)
            if di < len(door_connections):
                ri, rj = door_connections[di]
                ra, rb = f"room{ri + 1}", f"room{rj + 1}"
                door_name = f"door_{ra}_{rb}"
            else:
                door_name = f"door_{di + 1}"
            init_objs.append({"name": door_name, "type": "Door", "value": door_center})
            room_a = _point_to_room_name(vp_a, rooms)
            room_b = _point_to_room_name(vp_b, rooms)
            vp_a_name = f"vantage_{door_name}_a"
            vp_b_name = f"vantage_{door_name}_b"
            init_objs.append({"name": vp_a_name, "type": "VantagePoint", "value": vp_a})
            init_objs.append({"name": vp_b_name, "type": "VantagePoint", "value": vp_b})
            if room_a:
                preds.append({"type": "VantageInRoom", "args": [vp_a_name, room_a]})
            if room_b:
                preds.append({"type": "VantageInRoom", "args": [vp_b_name, room_b]})
            if di < len(door_connections):
                ri, rj = door_connections[di]
                ra, rb = f"room{ri + 1}", f"room{rj + 1}"
                preds.append({"type": "DoorConnectsRooms", "args": [door_name, ra, rb]})
                preds.append({"type": "DoorConnectsRooms", "args": [door_name, rb, ra]})
                v_ra = vp_a_name if room_a == ra else vp_b_name
                v_rb = vp_b_name if room_a == ra else vp_a_name
                preds.append({"type": "DoorConnectsVantages", "args": [door_name, v_ra, v_rb]})
                preds.append({"type": "DoorConnectsVantages", "args": [door_name, v_rb, v_ra]})
            if door_name in getattr(pln_ctx, "_doors_blocked", set()):
                preds.append({"type": "DoorIsBlocked", "args": [door_name]})

        obs_positions = Nav2DRoomsEnv.nav_obstacle_positions_from_state_vector(
            state, unseen_targ=getattr(pln_ctx, "unseen_targ", False)
        )
        visible_positions = _extract_visible_locations_from_state(state) or []
        # if visible_positions:
        #     obs_positions = list(obs_positions) + [
        #         np.asarray(vp, dtype=np.float64).flatten()[:2]
        #         for vp in visible_positions
        #     ]
        for i, op in enumerate(obs_positions):
            init_objs.append(
                {
                    "name": f"obs_{i + 1}",
                    "type": "Obstacle",
                    "value": op.tolist(),
                }
            )

        rob_pos = state[:2]
        ml_targ_room = _point_to_room_name(val_xy, rooms)
        ml_targ_color_room = _point_to_room_name(color_xy, rooms)
        rob_room = _point_to_room_name(rob_pos, rooms)
        if rob_room:
            preds.append({"type": "RobotInRoom", "args": ["rob", rob_room]})
        if ml_targ_room:
            preds.append({"type": "TargetInRoom", "args": ["ml_targ", ml_targ_room]})
        if ml_targ_color_room:
            preds.append({"type": "TargetColorLocInRoom", "args": ["ml_targ", ml_targ_color_room]})
        if _possible_targ_from_belief(pln_ctx.belief, val_xy, color_xy, pln_ctx):
            preds.append({"type": "PossibleTarg", "args": ["ml_targ"]})
        if sym_target_known:
            preds.append({"type": "CertainTargLoc", "args": ["ml_targ"]})
            bel = getattr(pln_ctx, "belief", None)
            if bel is not None and np.asarray(bel).ndim == 2 and np.asarray(bel).shape[1] >= 4:
                preds.append({"type": "TargetColorKnown", "args": ["ml_targ"]})

    def env_step(self, pln_ctx, plan, a_num):
        """Update belief after refinement step using true target in pln_ctx.state (matches env visibility)."""
        if not hasattr(pln_ctx, "belief") or pln_ctx.belief is None:
            return pln_ctx
        action = plan.actions[a_num]
        ts = action.active_timesteps
        rob = plan.params.get("rob")
        if rob is None:
            return pln_ctx
        state_vec = np.asarray(pln_ctx.state, dtype=np.float64)
        if len(state_vec) < 4:
            return pln_ctx
        robot_pos = rob.pose[:, ts[1]].flatten()
        true_target = state_vec[2:4]
        _, rooms, _, _ = _parse_rooms_doors_from_state(pln_ctx.state)
        target_observed = _target_observable_from_robot(robot_pos, true_target, rooms, VIEW_RANGE)
        visible_target = _true_visible_target_from_state(pln_ctx.state)
        pln_ctx.belief = _update_belief(
            pln_ctx.belief,
            robot_pos,
            true_target,
            self._rng,
            rooms=rooms,
            view_range=VIEW_RANGE,
            visible_target_pos=visible_target,
        )
        if target_observed:
            pln_ctx.target_color_idx = _extract_target_color_idx_from_state(pln_ctx.state)
            pln_ctx.true_visible_target = (
                np.asarray(visible_target, dtype=np.float64).flatten()[:2]
                if visible_target is not None
                else np.asarray(true_target, dtype=np.float64).flatten()[:2]
            )
            pln_ctx.visible_locations = _extract_visible_locations_from_state(pln_ctx.state)
        new_ml_targ = _ml_targ_from_belief_via_env(pln_ctx.belief, robot_pos, pln_ctx.state)
        pln_ctx.state = np.asarray(pln_ctx.state, dtype=np.float64).copy()
        pln_ctx.state[:2] = robot_pos
        if new_ml_targ is not None:
            t_flat = np.asarray(new_ml_targ, dtype=np.float64).ravel()
            pln_ctx.state[2:4] = plan.params["ml_targ"].value[:, 0]
            pln_ctx.state[4:6] = plan.params["ml_targ"].color_loc[:, 0]
        return pln_ctx

    def env_step_rollout(self, pln_ctx, plan, act_idx, states_visited, env=None):
        """Update belief after rollout; sync full state (map, obstacles, belief tail) and doors_blocked from env."""
        if env is not None:
            pln_ctx._doors_blocked = getattr(env, "_doors_blocked", set())
        if not states_visited or not hasattr(pln_ctx, "belief") or pln_ctx.belief is None:
            return pln_ctx
        last_state = np.asarray(states_visited[-1], dtype=np.float64)
        if len(last_state) < 4:
            return pln_ctx
        robot_pos = last_state[:2]
        true_target = last_state[2:4]
        true_visible_target = last_state[4:6]
        _, rooms, _, _ = _parse_rooms_doors_from_state(last_state)
        # If target was observable at any step (same room + view range), use that pose for collapse
        for state in states_visited:
            s = np.asarray(state, dtype=np.float64)
            if len(s) >= 4:
                rp, tt = s[:2], s[2:4]
                if _target_observable_from_robot(rp, tt, rooms, VIEW_RANGE):
                    robot_pos, true_target = rp, tt
                    break
        target_observed = _target_observable_from_robot(robot_pos, true_target, rooms, VIEW_RANGE)
        pln_ctx.belief = _update_belief(
            pln_ctx.belief,
            robot_pos,
            true_target,
            self._rng,
            rooms=rooms,
            view_range=VIEW_RANGE,
            visible_target_pos=true_visible_target,
        )
        last_move = (
            (last_state[:2] - np.asarray(states_visited[-2][:2], dtype=np.float64))
            if len(states_visited) >= 2
            else np.zeros(2)
        )
        new_ml_targ = _ml_targ_from_belief_via_env(
            pln_ctx.belief, robot_pos, last_state, last_move=last_move
        )
        pln_ctx.state = last_state.copy()
        if new_ml_targ is not None:
            t_flat = np.asarray(new_ml_targ, dtype=np.float64).ravel()
            pln_ctx.state[2:4] = plan.params["ml_targ"].value[:, 0]
            pln_ctx.state[4:6] = plan.params["ml_targ"].color_loc[:, 0]
        return pln_ctx

    def modify_preds_from_failure(self, fail_info, pln_ctx, plan, a_num, env=None):
        """Reset ml_targ from belief for replanning; update symbolic state (TargetInRoom, TargetColorLocInRoom) via fail_info.
        Removes those room predicates, then adds the correct ones back."""
        if env is not None:
            fail_info = apply_door_blocked_on_nav_failure(fail_info, pln_ctx, plan, a_num, env)
        if not hasattr(pln_ctx, "belief") or pln_ctx.belief is None:
            return fail_info
        rob = plan.params.get("rob")
        state = np.asarray(pln_ctx.state, dtype=np.float64)
        robot_for_sym = None
        if rob is not None and a_num < len(plan.actions):
            ts0 = plan.actions[a_num].active_timesteps[0]
            robot_for_sym = rob.pose[:, ts0].flatten()[:2]
        sym_target_known = _symbolic_target_known_for_planning(
            state, pln_ctx.belief, robot_xy=robot_for_sym
        )
        
        last_move = np.zeros(2)
        if rob is not None and a_num > 0:
            action = plan.actions[a_num]
            prev_action = plan.actions[a_num - 1]
            ts, prev_ts = action.active_timesteps, prev_action.active_timesteps
            last_move = (rob.pose[:, ts[0]] - rob.pose[:, prev_ts[1]]).flatten()
        robot_for_ml = (
            robot_for_sym
            if robot_for_sym is not None
            else state[:2].astype(np.float64).flatten()[:2]
        )
        new_ml_targ = _ml_targ_from_belief_via_env(
            pln_ctx.belief, robot_for_ml, state, last_move=last_move
        )
        if new_ml_targ is None:
            return fail_info

        pln_ctx.state = pln_ctx.state.copy()
        t_flat = np.asarray(new_ml_targ, dtype=np.float64).ravel()
        pln_ctx.state[2:4] = t_flat[:2]
        _set_plan_target_value(plan, t_flat[:2])
        if t_flat.size >= 4 and len(pln_ctx.state) >= 6:
            pln_ctx.state[4:6] = t_flat[2:4]
            _set_plan_target_color_loc_value(plan, t_flat[2:4])
        _, rooms, _, _ = _parse_rooms_doors_from_state(pln_ctx.state)
        if not rooms:
            return fail_info

        # Remove hl_state target-room and certainty preds so we can replace with current belief.
        fail_info[:] = [
            p
            for p in fail_info
            if p["pred"].get_type()
            not in [
                "TargetInRoom",
                "TargetColorLocInRoom",
                "CertainTargLoc",
                "TargetColorKnown",
                "SuccessfulObserve",
            ]
        ]

        # Add the correct TargetInRoom back
        target_schema = plan.domain.pred_schemas.get("TargetInRoom")
        if target_schema is None or "ml_targ" not in plan.params:
            return fail_info

        new_targ_room = _point_to_room_name(t_flat[:2], rooms)
        if new_targ_room and new_targ_room in plan.params:
            pred = target_schema.pred_class(
                name="mtarg_room",
                params=[plan.params["ml_targ"], plan.params[new_targ_room]],
                expected_param_types=target_schema.expected_params,
                env=pln_ctx,
            )
            fail_info.append({
                "pred": pred,
                "negated": False,
                "active_timesteps": (a_num, a_num),
                "hl_info": "hl_state",
            })

        colorloc_schema = plan.domain.pred_schemas.get("TargetColorLocInRoom")
        if colorloc_schema is not None and "ml_targ" in plan.params:
            color_xy = t_flat[2:4] if t_flat.size >= 4 else t_flat[:2]
            new_color_room = _point_to_room_name(color_xy, rooms)
            if new_color_room and new_color_room in plan.params:
                pred_c = colorloc_schema.pred_class(
                    name="mtarg_colorloc_room",
                    params=[plan.params["ml_targ"], plan.params[new_color_room]],
                    expected_param_types=colorloc_schema.expected_params,
                    env=pln_ctx,
                )
                fail_info.append({
                    "pred": pred_c,
                    "negated": False,
                    "active_timesteps": (a_num, a_num),
                    "hl_info": "hl_state",
                })

        possible_schema = plan.domain.pred_schemas.get("PossibleTarg")
        color_xy = t_flat[2:4] if t_flat.size >= 4 else t_flat[:2]
        if (
            possible_schema is not None
            and "ml_targ" in plan.params
            and _possible_targ_from_belief(pln_ctx.belief, t_flat[:2], color_xy, pln_ctx)
        ):
            pred_p = possible_schema.pred_class(
                name="mtarg_possible",
                params=[plan.params["ml_targ"]],
                expected_param_types=possible_schema.expected_params,
                env=pln_ctx,
            )
            fail_info.append({
                "pred": pred_p,
                "negated": False,
                "active_timesteps": (a_num, a_num),
                "hl_info": "hl_state",
            })

        if sym_target_known and "ml_targ" in plan.params:
            certain_schema = plan.domain.pred_schemas.get("CertainTargLoc")
            if certain_schema is not None:
                pred_cert = certain_schema.pred_class(
                    name="certain_targ_loc_hl_state",
                    params=[plan.params["ml_targ"]],
                    expected_param_types=certain_schema.expected_params,
                    env=pln_ctx,
                )
                fail_info.append({
                    "pred": pred_cert,
                    "negated": False,
                    "active_timesteps": (a_num, a_num),
                    "hl_info": "hl_state",
                })
            bel = getattr(pln_ctx, "belief", None)
            if (
                bel is not None
                and np.asarray(bel).ndim == 2
                and np.asarray(bel).shape[1] >= 4
            ):
                color_known_schema = plan.domain.pred_schemas.get("TargetColorKnown")
                if color_known_schema is not None:
                    pred_ck = color_known_schema.pred_class(
                        name="target_color_known_hl_state",
                        params=[plan.params["ml_targ"]],
                        expected_param_types=color_known_schema.expected_params,
                        env=pln_ctx,
                    )
                    fail_info.append({
                        "pred": pred_ck,
                        "negated": False,
                        "active_timesteps": (a_num, a_num),
                        "hl_info": "hl_state",
                    })

        return fail_info

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        """Use the base nav retiming, including the appended action-level commit."""
        return super().get_controls_from_action(plan, act_idx, custom_rollout_logic)
