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
)

# Match Nav2DRoomsEnv default view_range for same-room + radius visibility.
VIEW_RANGE = 2.0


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


def _ml_targ_from_belief_via_env(belief, robot_pos, state, last_move=None):
    """Call Nav2DRoomsEnv.ml_targ_from_belief with parsed state. Plan_logic entry point."""
    _, rooms, doors, door_connections = _parse_rooms_doors_from_state(state)
    map_diag = _map_diagonal_from_state(state)
    prior = _extract_belief_from_state(state)
    is_visited = _extract_prior_is_visited_from_state(state)
    visited_room_indices = _visited_room_indices_from_prior(prior, is_visited, rooms) if rooms else None
    possible_locations = _extract_possible_locations_from_state(state)
    target_seen = is_visited is not None and len(is_visited) > 0 and all(is_visited)
    if target_seen:
        possible_locations = None
    true_target = state[2:4].copy() if len(state) >= 4 else None
    prior_is_visited = None
    if is_visited is not None and belief is not None and len(is_visited) == len(belief):
        prior_is_visited = is_visited
    return Nav2DRoomsEnv.ml_targ_from_belief(
        belief, robot_pos, rooms, doors, door_connections, map_diag, last_move,
        visited_room_indices=visited_room_indices,
        possible_locations=possible_locations,
        target_seen=target_seen,
        true_target=true_target,
        prior_is_visited=prior_is_visited,
    )


def _extract_belief_from_state(state):
    """Extract prior particles (belief) from full nav_2d state."""
    state = np.asarray(state, dtype=np.float64)
    pose_len = 4
    if len(state) < pose_len + 2:
        return None
    _, rooms, doors, _ = _parse_rooms_doors_from_state(state)
    if not rooms:
        return None
    map_start = pose_len + 2
    n_rooms = int(state[pose_len])
    n_doors = int(state[pose_len + 1])
    map_end = map_start + n_rooms * 4 + n_doors * 4
    if len(state) < map_end + 1:
        return None
    n_prior = int(state[map_end])
    if n_prior <= 0 or len(state) < map_end + 1 + n_prior * 2:
        return None
    prior_flat = state[map_end + 1 : map_end + 1 + n_prior * 2]
    return prior_flat.reshape(n_prior, 2).copy()


def _extract_prior_is_visited_from_state(state):
    """Extract is_visited flags for prior particles from full nav_2d state.
    Returns list of bool (True=visited) or None if not present."""
    state = np.asarray(state, dtype=np.float64)
    pose_len = 4
    if len(state) < pose_len + 2:
        return None
    map_start = pose_len + 2
    n_rooms = int(state[pose_len])
    n_doors = int(state[pose_len + 1])
    map_end = map_start + n_rooms * 4 + n_doors * 4
    n_prior = int(state[map_end]) if len(state) > map_end else 0
    prior_len = 1 + n_prior * 2 + n_prior
    if n_prior <= 0 or len(state) < map_end + prior_len:
        return None
    is_visited_flat = state[map_end + 1 + n_prior * 2 : map_end + prior_len]
    return [bool(v > 0.5) for v in is_visited_flat]


def _extract_possible_locations_from_state(state):
    """Extract possible target locations from full nav_2d state (when unseen_targ).
    Returns list of (x,y) or None if not present."""
    state = np.asarray(state, dtype=np.float64)
    pose_len, rooms, _, _ = _parse_rooms_doors_from_state(state)
    if len(state) < pose_len + 2 or not rooms:
        return None
    map_start = pose_len + 2
    n_rooms = int(state[pose_len])
    n_doors = int(state[pose_len + 1])
    map_end = map_start + n_rooms * 4 + n_doors * 4
    n_prior = int(state[map_end]) if len(state) > map_end else 0
    prior_len = 1 + n_prior * 2 + n_prior
    prior_end = map_end + prior_len
    if len(state) < prior_end + 1:
        return None
    n_possible = int(state[prior_end])
    possible_len = 1 + n_possible * 2
    if n_possible <= 0 or len(state) < prior_end + possible_len:
        return None
    possible_flat = state[prior_end + 1 : prior_end + possible_len]
    return [(float(possible_flat[i * 2]), float(possible_flat[i * 2 + 1])) for i in range(n_possible)]


class Nav2DBeliefPlnCtx:
    """Planning context with belief: state, belief particles, true_target (state[2:4])."""

    def __init__(self, state, belief=None):
        self.state = np.array(state, dtype=np.float64)
        self.belief = belief if belief is not None else _extract_belief_from_state(state)
        if self.belief is None and len(self.state) >= 4:
            self.belief = np.array([self.state[2:4]], dtype=np.float64)
        self.true_target = self.state[2:4].copy() if len(self.state) >= 4 else None

    def get_state_inds(self):
        return {
            ("rob", "pose"): np.arange(2),
            ("ml_targ", "value"): np.arange(2, 4),
        }


def _update_belief(belief, robot_pos, target_pos, rng=None, rooms=None, view_range=None):
    """Update belief: collapse to true target only if observable (same room + within view_range, like env).
    Else resample from particles not currently visible from the robot (same rule as env is_visited)."""
    if belief is None or len(belief) == 0:
        return belief
    rng = rng or np.random.default_rng()
    vr = float(view_range) if view_range is not None else float(VIEW_RANGE)
    robot_pos = np.asarray(robot_pos, dtype=np.float64).flatten()
    target_pos = np.asarray(target_pos, dtype=np.float64).flatten()
    belief = np.asarray(belief, dtype=np.float64)

    if _target_observable_from_robot(robot_pos, target_pos, rooms or [], vr):
        n = len(belief)
        new_belief = np.tile(target_pos, (n, 1)).astype(np.float64)
    else:
        # Match env step: particle visible iff same room and dist_sq < view_range_sq
        view_range_sq = vr * vr
        same = _same_room_mask_robot_particles(robot_pos, belief, rooms or [])
        dists_sq = np.sum((belief - robot_pos) ** 2, axis=1)
        visible = same & (dists_sq < view_range_sq)
        far_mask = ~visible
        far_particles = belief[far_mask]
        if len(far_particles) == 0:
            far_particles = belief
        idx = rng.integers(0, len(far_particles), size=len(belief))
        new_belief = far_particles[idx].copy()

    return new_belief


def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    """Create Nav2DBeliefPlnCtx from env state with belief from prior particles."""
    state = env.get_state()
    belief = _extract_belief_from_state(state)
    pln_ctx = Nav2DBeliefPlnCtx(state, belief)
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
        return get_plan_ctx(env, trajectory, model_save_path, acts, config, model_locks)

    def populate_problem_file(self, problem_file, pln_ctx):
        """Set rob pose, ml_targ from belief (best guess or 0th particle for RobotAtCertainTarget), rooms/doors, predicates.
        If robot starts close to true target, update belief to collapse so agent sees target initially.
        Belief is subsampled from unseen particles only when building PlnCtx from state."""
        state = np.asarray(pln_ctx.state, dtype=np.float64)
        if len(state) < 4:
            return
        _, rooms, _, _ = _parse_rooms_doors_from_state(state)

        # Restrict belief to unseen particles only (subsample from unseen when building from state)
        if hasattr(pln_ctx, "belief") and pln_ctx.belief is not None and len(pln_ctx.belief) > 0:
            is_visited = _extract_prior_is_visited_from_state(state)
            if is_visited is not None and len(is_visited) == len(pln_ctx.belief):
                unseen_mask = np.array([not v for v in is_visited])
                unseen_particles = pln_ctx.belief[unseen_mask]
                if len(unseen_particles) > 0:
                    # Subsample from unseen only (bootstrap with replacement to maintain size)
                    n = len(pln_ctx.belief)
                    idx = self._rng.integers(0, len(unseen_particles), size=n)
                    pln_ctx.belief = unseen_particles[idx].copy()

        # Update belief with respect to true target at init: if robot can see target, collapse belief
        robot_pos = state[:2]
        true_target = state[2:4]
        if (
            hasattr(pln_ctx, "belief")
            and pln_ctx.belief is not None
            and len(pln_ctx.belief) > 0
            and _target_observable_from_robot(robot_pos, true_target, rooms, VIEW_RANGE)
        ):
            pln_ctx.belief = _update_belief(
                pln_ctx.belief, robot_pos, true_target, self._rng, rooms=rooms, view_range=VIEW_RANGE
            )
            pln_ctx.state = pln_ctx.state.copy()
            pln_ctx.state[2:4] = true_target
            state = pln_ctx.state

        goals = problem_file.get("goals", [])
        use_0th_particle = any(g.get("type") == "RobotAtCertainTarget" for g in goals)
        ml_targ_val = _ml_targ_from_belief_via_env(pln_ctx.belief, state[:2], state)
        if ml_targ_val is None:
            ml_targ_val = state[2:4].copy()

        plan_attrs = {
            ("rob", "pose"): state[:2].tolist(),
            ("ml_targ", "value"): ml_targ_val.tolist(),
        }

        for obj in problem_file.get("init_objs", []):
            for attr in ("pose", "value"):
                key = (obj["name"], attr)
                if key in plan_attrs:
                    obj[attr] = plan_attrs[key]

        _, _, doors, door_connections = _parse_rooms_doors_from_state(state)
        if not rooms:
            return

        init_objs = problem_file.setdefault("init_objs", [])
        init_objs[:] = [o for o in init_objs if o.get("type") not in ("Room", "Door", "VantagePoint")]
        preds = problem_file.setdefault("init_preds", [])
        preds[:] = [
            p
            for p in preds
            if p.get("type")
            not in ("DoorConnectsRooms", "DoorConnectsVantages", "RobotInRoom", "TargetInRoom", "VantageInRoom")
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

        rob_pos = state[:2]
        targ_room = _point_to_room_name(ml_targ_val, rooms)
        rob_room = _point_to_room_name(rob_pos, rooms)
        if rob_room:
            preds.append({"type": "RobotInRoom", "args": ["rob", rob_room]})
        if targ_room:
            preds.append({"type": "TargetInRoom", "args": ["ml_targ", targ_room]})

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
        pln_ctx.belief = _update_belief(
            pln_ctx.belief, robot_pos, true_target, self._rng, rooms=rooms, view_range=VIEW_RANGE
        )
        new_ml_targ = _ml_targ_from_belief_via_env(pln_ctx.belief, robot_pos, pln_ctx.state)
        pln_ctx
        if new_ml_targ is not None:
            pln_ctx.state = pln_ctx.state.copy()
        return pln_ctx

    def env_step_rollout(self, pln_ctx, plan, act_idx, states_visited):
        """Update belief after rollout step; use true target from visited states.
        If the target was observable at any step (same room and within view range), use that pose for collapse."""
        if not states_visited or not hasattr(pln_ctx, "belief") or pln_ctx.belief is None:
            return pln_ctx
        last_state = np.asarray(states_visited[-1], dtype=np.float64)
        if len(last_state) < 4:
            return pln_ctx
        robot_pos = last_state[:2]
        true_target = last_state[2:4]
        _, rooms, _, _ = _parse_rooms_doors_from_state(pln_ctx.state)
        # If target was observable at any step (same room + view range), use that pose for collapse
        for state in states_visited:
            s = np.asarray(state, dtype=np.float64)
            if len(s) >= 4:
                rp, tt = s[:2], s[2:4]
                if _target_observable_from_robot(rp, tt, rooms, VIEW_RANGE):
                    robot_pos, true_target = rp, tt
                    break
        pln_ctx.belief = _update_belief(
            pln_ctx.belief, robot_pos, true_target, self._rng, rooms=rooms, view_range=VIEW_RANGE
        )
        last_move = (
            (last_state[:2] - np.asarray(states_visited[-2][:2], dtype=np.float64))
            if len(states_visited) >= 2
            else np.zeros(2)
        )
        new_ml_targ = _ml_targ_from_belief_via_env(pln_ctx.belief, robot_pos, pln_ctx.state, last_move=last_move)
        if new_ml_targ is not None:
            pln_ctx.state = states_visited[-1].copy()
        return pln_ctx

    def modify_preds_from_failure(self, fail_info, pln_ctx, plan, a_num):
        """Reset ml_targ from belief for replanning; update symbolic state (TargetInRoom) via fail_info.
        Removes all TargetInRoom predicates, then adds the correct one back."""
        if not hasattr(pln_ctx, "belief") or pln_ctx.belief is None:
            return fail_info
        rob = plan.params.get("rob")
        last_move = np.zeros(2)
        if rob is not None and a_num > 0:
            action = plan.actions[a_num]
            prev_action = plan.actions[a_num - 1]
            ts, prev_ts = action.active_timesteps, prev_action.active_timesteps
            last_move = (rob.pose[:, ts[0]] - rob.pose[:, prev_ts[1]]).flatten()
        new_ml_targ = _ml_targ_from_belief_via_env(pln_ctx.belief, pln_ctx.state[:2], pln_ctx.state, last_move=last_move)
        if new_ml_targ is None:
            return fail_info

        pln_ctx.state = pln_ctx.state.copy()
        pln_ctx.state[2:4] = new_ml_targ
        plan.params["ml_targ"].value[:, 0] = new_ml_targ

        _, rooms, _, _ = _parse_rooms_doors_from_state(pln_ctx.state)
        if not rooms:
            return fail_info

        # Remove all TargetInRoom predicates from fail_info
        fail_info[:] = [p for p in fail_info if p["pred"].get_type() != "TargetInRoom"]

        # Add the correct TargetInRoom back
        target_schema = plan.domain.pred_schemas.get("TargetInRoom")
        if target_schema is None or "ml_targ" not in plan.params:
            return fail_info

        new_targ_room = _point_to_room_name(new_ml_targ, rooms)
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

        return fail_info

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        """Reuse nav_2d retimed controls. After nav_to_certain_targ, append 3 no-op steps."""
        controls = super().get_controls_from_action(plan, act_idx, custom_rollout_logic)
        return controls
