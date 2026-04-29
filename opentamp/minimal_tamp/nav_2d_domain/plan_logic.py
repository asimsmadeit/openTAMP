"""
Planning domain elements for the 2D navigation environment (nav_2d_rooms).
"""
import numpy as np

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv, _compute_walls_and_door_connections
from opentamp.minimal_tamp.custom_plan_logic import AbstractCustomPlanLogic


class TestSpenPlnCtx:
    """Planning context for nav_2d: stores initial state x0 from env.get_state()."""

    def __init__(self, x0):
        self.x0 = np.array(x0, dtype=np.float64)
        self.state = self.x0.copy()

    def get_state_inds(self):
        """State indices for solver: robot pose 0:2, target value 2:4."""
        return {
            ("rob", "pose"): np.arange(2),
            ("ml_targ", "value"): np.arange(2, 4),
        }


def get_plan_ctx(env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
    """Create TestSpenPlnCtx from env state."""
    x0 = env.get_state()
    pln_ctx = TestSpenPlnCtx(x0)
    pln_ctx.unseen_targ = getattr(env, "unseen_targ", False)
    pln_ctx._doors_blocked = getattr(env, "_doors_blocked", set())
    if acts is not None:
        pln_ctx.acts = acts
    env.pln_ctx = pln_ctx
    return pln_ctx


def _parse_rooms_doors_from_state(state):
    """
    Parse rooms and doors from nav_2d state vector.
    State layout: [robot(2), target(2) or robot(2),object(2),target(2), n_rooms, n_doors, rooms_flat..., doors_flat...]
    Returns (pose_len, rooms, doors, door_connections).
    """
    state = np.asarray(state, dtype=np.float64)
    def _valid_layout(candidate_pose_len):
        if len(state) < candidate_pose_len + 2:
            return False
        n_rooms_f = state[candidate_pose_len]
        n_doors_f = state[candidate_pose_len + 1]
        if abs(n_rooms_f - round(n_rooms_f)) > 1e-6 or abs(n_doors_f - round(n_doors_f)) > 1e-6:
            return False
        n_rooms_i = int(round(n_rooms_f))
        n_doors_i = int(round(n_doors_f))
        if n_rooms_i <= 0 or n_rooms_i > 50 or n_doors_i < 0 or n_doors_i > 100:
            return False
        return len(state) >= candidate_pose_len + 2 + n_rooms_i * 4 + n_doors_i * 4

    # Infer pose_len: nav legacy=4, nav color task/manipulation=6.
    pose_len = 6 if _valid_layout(6) else 4
    if len(state) < pose_len + 2:
        return pose_len, [], [], []

    n_rooms = int(state[pose_len])
    n_doors = int(state[pose_len + 1])
    if n_rooms <= 0:
        return pose_len, [], [], []

    map_start = pose_len + 2
    rooms_flat = state[map_start : map_start + n_rooms * 4]
    doors_flat = state[map_start + n_rooms * 4 : map_start + n_rooms * 4 + n_doors * 4]

    rooms = [
        (
            (float(rooms_flat[i * 4]), float(rooms_flat[i * 4 + 1])),
            (float(rooms_flat[i * 4 + 2]), float(rooms_flat[i * 4 + 3])),
        )
        for i in range(n_rooms)
    ]
    doors = [
        (
            (float(doors_flat[i * 4]), float(doors_flat[i * 4 + 1])),
            (float(doors_flat[i * 4 + 2]), float(doors_flat[i * 4 + 3])),
        )
        for i in range(n_doors)
    ]
    rooms = [tuple(r) for r in rooms]
    doors = [tuple(d) for d in doors]
    _, door_connections = _compute_walls_and_door_connections(rooms, doors)
    return pose_len, rooms, doors, door_connections


def _point_to_room_name(point, rooms):
    """Return room name (room1, room2, ...) if point is inside a room, else None."""
    x, y = float(point[0]), float(point[1])
    for i, room in enumerate(rooms):
        (x_lo, y_lo), (x_hi, y_hi) = room
        if x_lo <= x <= x_hi and y_lo <= y <= y_hi:
            return f"room{i + 1}"
    return None


def door_blocked_name_if_room_change_not_completed(env, plan, a_num):
    """If rollout failed on navigate_to_other_room and robot never entered the other room, return door param name."""
    if env is None or a_num >= len(plan.actions):
        return None
    act = plan.actions[a_num]
    if act.name != "navigate_to_other_room":
        return None
    _, rooms, _, _ = _parse_rooms_doors_from_state(env.get_state())
    if not rooms:
        return None
    robot = np.asarray(env._state, dtype=np.float64).flatten()[:2]
    rname = _point_to_room_name(robot, rooms)
    start_room = act.params[1].name
    other_room = act.params[2].name
    door = act.params[3]
    if rname == start_room and rname != other_room:
        return door.name
    return None


def apply_door_blocked_on_nav_failure(fail_info, pln_ctx, plan, a_num, env):
    """Add DoorIsBlocked to symbolic failure state when a room-change attempt never left the start room."""
    dn = door_blocked_name_if_room_change_not_completed(env, plan, a_num)
    if dn is None:
        return fail_info
    if not hasattr(env, "_doors_blocked"):
        env._doors_blocked = set()
    env._doors_blocked.add(dn)
    pln_ctx._doors_blocked = env._doors_blocked
    schema = plan.domain.pred_schemas.get("DoorIsBlocked")
    if schema is None or dn not in plan.params:
        return fail_info
    pred = schema.pred_class(
        name="door_blocked_state",
        params=[plan.params[dn]],
        expected_param_types=schema.expected_params,
        env=pln_ctx,
    )
    fail_info.append(
        {
            "pred": pred,
            "negated": False,
            "active_timesteps": (a_num, a_num),
            "hl_info": "hl_state",
        }
    )
    return fail_info


class Nav2DCustomPlanLogic(AbstractCustomPlanLogic):
    """Custom plan logic for nav_2d: uses defaults except populate_problem_file for rooms/doors."""

    def get_plan_ctx(self, env, trajectory=None, model_save_path=None, acts=None, config=None, model_locks=None):
        return get_plan_ctx(env, trajectory, model_save_path, acts, config, model_locks)

    def populate_problem_file(self, problem_file, pln_ctx):
        """Populate problem file with rob/ml_targ attrs and room + door objects from pln_ctx.state."""
        state = np.asarray(pln_ctx.state, dtype=np.float64)
        if len(state) < 4:
            return
        plan_attrs = {
            ("rob", "pose"): state[:2].tolist(),
            ("rob", "guess_act"): [0.0],
            ("ml_targ", "value"): state[2:4].tolist(),
        }

        # Update existing init_objs with plan attrs (legacy NavEnv pattern)
        for obj in problem_file.get("init_objs", []):
            for attr in ("pose", "guess_act", "value"):
                key = (obj["name"], attr)
                if key in plan_attrs:
                    obj[attr] = plan_attrs[key]

        # Parse rooms and doors from state
        _, rooms, doors, door_connections = _parse_rooms_doors_from_state(state)
        if not rooms:
            return

        # Remove existing Room, Door, VantagePoint, RobotInRoom, TargetInRoom, DoorConnectsRooms, DoorConnectsVantages, VantageInRoom
        init_objs = problem_file.setdefault("init_objs", [])
        init_objs[:] = [
            o for o in init_objs if o.get("type") not in ("Room", "Door", "VantagePoint", "Obstacle")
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
                "VantageInRoom",
                "DoorIsBlocked",
            )
        ]

        # Add Room objects: room1, room2, ...
        for i, room in enumerate(rooms):
            (x_lo, y_lo), (x_hi, y_hi) = room
            centroid = [(x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0]
            init_objs.append({
                "name": f"room{i + 1}",
                "type": "Room",
                "value": centroid,
                "low_bound": [x_lo, y_lo],
                "high_bound": [x_hi, y_hi],
            })

        def _door_vantage_points(door):
            """Two points 1.0 from door center each side, 2.0 apart total."""
            (dx0, dy0), (dx1, dy1) = door
            cx = (dx0 + dx1) / 2.0
            cy = (dy0 + dy1) / 2.0
            half = 1.0
            if abs(dx1 - dx0) < 1e-8:  # vertical door
                return ([cx + half, cy], [cx - half, cy])
            else:  # horizontal door
                return ([cx, cy + half], [cx, cy - half])

        # Add Door objects (value only), VantagePoints, DoorConnectsRooms, DoorConnectsVantages, VantageInRoom
        for di, door in enumerate(doors):
            (dx0, dy0), (dx1, dy1) = door
            door_center = [(dx0 + dx1) / 2.0, (dy0 + dy1) / 2.0]
            vp_a, vp_b = _door_vantage_points(door)
            if di < len(door_connections):
                ri, rj = door_connections[di]
                ra = f"room{ri + 1}"
                rb = f"room{rj + 1}"
                door_name = f"door_{ra}_{rb}"
            else:
                door_name = f"door_{di + 1}"
            init_objs.append({
                "name": door_name,
                "type": "Door",
                "value": door_center,
            })
            # Assign vantages to rooms by which side they lie on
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
                # DoorConnectsVantages(door, v_ra, v_rb): v_ra in ra, v_rb in rb
                v_ra = vp_a_name if room_a == ra else vp_b_name
                v_rb = vp_b_name if room_a == ra else vp_a_name
                preds.append({"type": "DoorConnectsVantages", "args": [door_name, v_ra, v_rb]})
                preds.append({"type": "DoorConnectsVantages", "args": [door_name, v_rb, v_ra]})
            if door_name in getattr(pln_ctx, "_doors_blocked", set()):
                preds.append({"type": "DoorIsBlocked", "args": [door_name]})

        # Add RobotInRoom and TargetInRoom from initial state
        rob_pos = state[:2]
        targ_pos = state[2:4]
        rob_room = _point_to_room_name(rob_pos, rooms)
        targ_room = _point_to_room_name(targ_pos, rooms)
        if rob_room:
            preds.append({"type": "RobotInRoom", "args": ["rob", rob_room]})
        if targ_room:
            preds.append({"type": "TargetInRoom", "args": ["ml_targ", targ_room]})

        obs_positions = Nav2DRoomsEnv.nav_obstacle_positions_from_state_vector(
            state, unseen_targ=getattr(pln_ctx, "unseen_targ", False)
        )
        for i, op in enumerate(obs_positions):
            init_objs.append(
                {
                    "name": f"obs_{i + 1}",
                    "type": "Obstacle",
                    "value": op.tolist(),
                }
            )

    def modify_preds_from_failure(self, fail_info, pln_ctx, plan, a_num, env=None):
        return apply_door_blocked_on_nav_failure(fail_info, pln_ctx, plan, a_num, env)

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        """Retimed XY controls with the action-level commit appended as the third env action dim."""
        action = plan.actions[act_idx]
        ts = action.active_timesteps
        rob = plan.params["rob"]
        pose = rob.pose[:, ts[0] : ts[1] + 1]  # (2, T+1)
        step_magnitude = 0.3
        commit = float(rob.guess_act[0, ts[1]]) if hasattr(rob, "guess_act") else 0.0

        # Build cumulative arc-length along path
        seg_lengths = []
        for i in range(pose.shape[1] - 1):
            d = np.linalg.norm(pose[:, i + 1] - pose[:, i])
            seg_lengths.append(d)
        cum_lengths = np.concatenate([[0], np.cumsum(seg_lengths)])
        total_length = cum_lengths[-1]

        if total_length < 1e-8:
            return [np.array([0.0, 0.0, commit], dtype=np.float32)]

        def _pos_at_arc_length(s_val):
            """Interpolate position on path at arc-length s_val (convex combination of waypoints)."""
            s_clamped = np.clip(s_val, 0.0, total_length)
            seg_idx = np.searchsorted(cum_lengths, s_clamped, side="right") - 1
            seg_idx = min(seg_idx, len(seg_lengths) - 1)
            if seg_lengths[seg_idx] < 1e-8:
                return pose[:, seg_idx + 1].copy()
            t_local = (s_clamped - cum_lengths[seg_idx]) / seg_lengths[seg_idx]
            p0 = pose[:, seg_idx]
            p1 = pose[:, seg_idx + 1]
            return p0 + t_local * (p1 - p0)

        # Walk along path in increments of step_magnitude; each control = displacement along path
        controls = []
        s = 0.0
        while s < total_length - 1e-8:
            step = min(step_magnitude, total_length - s)
            pos_start = _pos_at_arc_length(s)
            pos_end = _pos_at_arc_length(s + step)
            act = (pos_end - pos_start).astype(np.float32)
            controls.append(act)
            s += step
        base_controls = [control / 0.3 for control in controls] if controls else [np.array([0.0, 0.0], dtype=np.float32)]
        return [
            np.concatenate([np.asarray(control, dtype=np.float32).flatten()[:2], np.array([commit], dtype=np.float32)])
            for control in base_controls
        ]
