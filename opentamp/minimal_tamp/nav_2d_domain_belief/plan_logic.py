"""
Planning domain for nav_2d with belief over target location (searching problem).
PlanContext has belief from env particles; ml_targ is best guess from belief.
"""
from collections import deque
import numpy as np

from opentamp.envs.nav_2d_rooms_env import _heuristic_dist_rooms
from opentamp.minimal_tamp.nav_2d_domain.plan_logic import (
    Nav2DCustomPlanLogic,
    _parse_rooms_doors_from_state,
    _point_to_room_name,
)

CLOSE_THRESHOLD = 2.0
BELIEF_RADIUS = 2.0


def _map_diagonal_from_state(state):
    """Diagonal extent of the map from rooms in state."""
    _, rooms, _, _ = _parse_rooms_doors_from_state(state)
    if not rooms:
        return 1.0
    all_lo = np.min([r[0] for r in rooms], axis=0)
    all_hi = np.max([r[1] for r in rooms], axis=0)
    return float(np.linalg.norm(np.array(all_hi) - np.array(all_lo)))


def _point_in_room(p, room, eps=1e-6):
    """True if point p is inside room rect (matches env _rect_contains_point)."""
    (x_lo, y_lo), (x_hi, y_hi) = room
    return x_lo - eps <= p[0] <= x_hi + eps and y_lo - eps <= p[1] <= y_hi + eps


def _room_containing_point(p, rooms):
    """Return room index containing p, or None."""
    for ri, room in enumerate(rooms):
        if _point_in_room(p, room):
            return ri
    return None


def _room_hop_distance(r_robot, r_targ, door_connections):
    """Min number of door crossings from robot room to target room. BFS on room graph.
    Returns 0 if same room, else hops. Returns 999 if either room is None or unreachable."""
    if r_robot is None or r_targ is None:
        return 999
    if r_robot == r_targ:
        return 0
    # Build adjacency: room -> set of adjacent rooms
    adj = {}
    for ri, rj in door_connections:
        adj.setdefault(ri, set()).add(rj)
        adj.setdefault(rj, set()).add(ri)
    # BFS
    q = deque([(r_robot, 0)])
    seen = {r_robot}
    while q:
        r, hops = q.popleft()
        if r == r_targ:
            return hops
        for nb in adj.get(r, []):
            if nb not in seen:
                seen.add(nb)
                q.append((nb, hops + 1))
    return 999


def _ml_targ_from_belief(belief, robot_pos, state, last_move=None):
    """Pick ml_targ: optimize (density fraction) - (heuristic distance fraction).
    Uses heuristic path distance through rooms/doors (like GymEnv) instead of Euclidean.
    Room constraint: if robot's room has >5% of particles, only consider particles in that room.
    Cosine reward: prefer targets aligned with last movement direction."""
    if belief is None or len(belief) == 0:
        return None
    belief = np.asarray(belief, dtype=np.float64)
    robot_pos = np.asarray(robot_pos, dtype=np.float64).flatten()
    n = len(belief)
    _, rooms, doors, door_connections = _parse_rooms_doors_from_state(state)
    map_diag = _map_diagonal_from_state(state)
    if map_diag < 1e-8:
        map_diag = 1.0

    # Room constraint: if robot's room has >5% of particles, only consider particles in that room
    robot_room_idx = _room_containing_point(robot_pos, rooms) if rooms else None
    particles_in_robot_room = None
    if robot_room_idx is not None and rooms:
        particles_in_robot_room = [
            i for i in range(n) if _point_in_room(belief[i], rooms[robot_room_idx])
        ]
    frac_in_robot_room = len(particles_in_robot_room) / n if particles_in_robot_room else 0.0
    must_stay_in_room = frac_in_robot_room > 0.01

    last_move = np.asarray(last_move, dtype=np.float64).flatten() if last_move is not None else np.zeros(2)
    n_last = np.linalg.norm(last_move) + 1e-9

    def heuristic_dist_to_robot(targ):
        if not rooms:
            return float(np.linalg.norm(targ - robot_pos))
        return _heuristic_dist_rooms(robot_pos, targ, rooms, doors, door_connections)

    candidates = []
    for i in range(n):
        # Room constraint: if must stay, reject particles not in robot's room
        if must_stay_in_room and robot_room_idx is not None:
            if not _point_in_room(belief[i], rooms[robot_room_idx]):
                continue
        targ_room_idx = _room_containing_point(belief[i], rooms)
        room_swaps = _room_hop_distance(robot_room_idx, targ_room_idx, door_connections)
        dist_to_robot = heuristic_dist_to_robot(belief[i])
        dist_norm = dist_to_robot / map_diag
        dists = np.linalg.norm(belief - belief[i], axis=1)
        count_norm = np.sum(dists <= BELIEF_RADIUS) / n
        cos_sim = 0.0
        if n_last > 1e-6:
            vec_to_targ = belief[i] - robot_pos
            n_vec = np.linalg.norm(vec_to_targ) + 1e-9
            if n_vec > 1e-6:
                cos_sim = np.clip(np.dot(last_move, vec_to_targ) / (n_last * n_vec), -1, 1)
        # Lexicographic: (1) fewest room swaps, (2) closest heuristic dist, (3) cosine-weighed density
        candidates.append((room_swaps, 0.1 * dist_norm -count_norm, i))
    if not candidates:
        return belief[0].copy()
    assert not must_stay_in_room or sum([candidate[0] for candidate in candidates]) == 0, "Some candidate has room swaps if must stay"
    candidates.sort(key=lambda x: (x[0], x[1]))
    best_idx = candidates[0][2]
    return belief[best_idx].copy()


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


def _update_belief(belief, robot_pos, target_pos, rng=None):
    """Update belief: when close to target, collapse to target; else resample from particles NOT close to target."""
    if belief is None or len(belief) == 0:
        return belief
    rng = rng or np.random.default_rng()
    dist = np.linalg.norm(robot_pos - target_pos)
    if dist < CLOSE_THRESHOLD:
        n = len(belief)
        new_belief = np.tile(target_pos, (n, 1)).astype(np.float64)
    else:
        # Resample: bootstrap from particles not close ROBOT
        dists_to_targ = np.linalg.norm(belief - robot_pos, axis=1)
        far_mask = dists_to_targ >= CLOSE_THRESHOLD
        far_particles = belief[far_mask]
        if len(far_particles) == 0:
            far_particles = belief  # fallback if all particles are close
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
            and np.linalg.norm(robot_pos - true_target) < CLOSE_THRESHOLD
        ):
            pln_ctx.belief = _update_belief(pln_ctx.belief, robot_pos, true_target, self._rng)
            pln_ctx.state = pln_ctx.state.copy()
            pln_ctx.state[2:4] = true_target
            state = pln_ctx.state

        goals = problem_file.get("goals", [])
        use_0th_particle = any(g.get("type") == "RobotAtCertainTarget" for g in goals)
        ml_targ_val = _ml_targ_from_belief(pln_ctx.belief, state[:2], state)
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

        _, rooms, doors, door_connections = _parse_rooms_doors_from_state(state)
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
            (dx0, dy0), (dx1, dy1) = door
            cx = (dx0 + dx1) / 2.0
            cy = (dy0 + dy1) / 2.0
            if abs(dx1 - dx0) < 1e-8:
                return ([cx + 1.0, cy], [cx - 1.0, cy])
            return ([cx, cy + 1.0], [cx, cy - 1.0])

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
        """Update belief after refinement step; assume target at ml_targ."""
        if not hasattr(pln_ctx, "belief") or pln_ctx.belief is None:
            return pln_ctx
        action = plan.actions[a_num]
        ts = action.active_timesteps
        rob = plan.params.get("rob")
        ml_targ = plan.params.get("ml_targ")
        if rob is None or ml_targ is None:
            return pln_ctx
        robot_pos = rob.pose[:, ts[1]].flatten()
        target_pos = ml_targ.value[:, 0].flatten()
        pln_ctx.belief = _update_belief(pln_ctx.belief, robot_pos, target_pos, self._rng)
        new_ml_targ = _ml_targ_from_belief(pln_ctx.belief, robot_pos, pln_ctx.state)
        pln_ctx
        if new_ml_targ is not None:
            pln_ctx.state = pln_ctx.state.copy()
        return pln_ctx

    def env_step_rollout(self, pln_ctx, plan, act_idx, states_visited):
        """Update belief after rollout step; use TRUE target from env state.
        If target was seen at ANY step in the rollout (robot close to target), use that for collapse."""
        if not states_visited or not hasattr(pln_ctx, "belief") or pln_ctx.belief is None:
            return pln_ctx
        last_state = np.asarray(states_visited[-1], dtype=np.float64)
        if len(last_state) < 4:
            return pln_ctx
        robot_pos = last_state[:2]
        true_target = last_state[2:4]
        # If we saw the target at any step, use that step to trigger collapse
        for state in states_visited:
            s = np.asarray(state, dtype=np.float64)
            if len(s) >= 4:
                rp, tt = s[:2], s[2:4]
                if np.linalg.norm(rp - tt) < CLOSE_THRESHOLD:
                    robot_pos, true_target = rp, tt
                    break
        pln_ctx.belief = _update_belief(pln_ctx.belief, robot_pos, true_target, self._rng)
        last_move = (
            (last_state[:2] - np.asarray(states_visited[-2][:2], dtype=np.float64))
            if len(states_visited) >= 2
            else np.zeros(2)
        )
        new_ml_targ = _ml_targ_from_belief(pln_ctx.belief, robot_pos, pln_ctx.state, last_move=last_move)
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
        new_ml_targ = _ml_targ_from_belief(pln_ctx.belief, pln_ctx.state[:2], pln_ctx.state, last_move=last_move)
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
        """Reuse nav_2d retimed controls. For testing: append 3 no-op steps after each action."""
        controls = super().get_controls_from_action(plan, act_idx, custom_rollout_logic)
        return controls
