"""
Diagnostic script for Option 1 door logic in options_baseline (Doc 2).
Tests:
  1. _past_door_goal: does the returned point land inside a room?
  2. Is target_room_idx the room on the OTHER side of the door from the robot?
  3. Epsilon push distance: does it stay within the target room bounds?
  4. _find_nearest_door: does snapping from room centers pick the right door?
  5. OptionRewardWrapper.reset() for option 1: does _option_goal land in a room?
  6. is_option_done() for option 1: does it fire correctly on room crossing?

Run from openTAMP repo root:
  python test_door_logic.py
"""

import os
import sys
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("DISPLAY", "")

# Adjust if your repo root is different
sys.path.insert(0, os.path.abspath("."))

from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv8RoomProcUnseen

# ── Paste/import the helpers from Doc 2 options_baseline directly ──────────────
# (copy them here so we can test without importing the full training script)

DOOR_EPSILON_MULT = 2.0

def _room_center(room):
    (x_lo, y_lo), (x_hi, y_hi) = room
    return ((x_lo + x_hi) / 2, (y_lo + y_hi) / 2)

def _get_connected_rooms(env, room_idx):
    conn = set()
    for (r_a, r_b) in env.door_connections:
        if r_a == room_idx:
            conn.add(r_b)
        if r_b == room_idx:
            conn.add(r_a)
    return list(conn)

def _door_center(door):
    return np.array([(door[0][0] + door[1][0]) / 2,
                     (door[0][1] + door[1][1]) / 2], dtype=np.float64)

def _find_nearest_door(base, xy):
    if not base.doors:
        return None, None
    xy = np.asarray(xy, dtype=np.float64)
    best_dist = float('inf')
    best_center, best_idx = None, None
    for di, door in enumerate(base.doors):
        center = _door_center(door)
        dist = np.linalg.norm(xy - center)
        if dist < best_dist:
            best_dist = dist
            best_center = center
            best_idx = di
    return best_center, best_idx

def _past_door_goal(base, door_idx):
    robot_room = base._room_index_of_point(base._state)
    ra, rb = base.door_connections[door_idx]
    target_room = rb if ra == robot_room else ra

    door_c = _door_center(base.doors[door_idx])
    room_c = np.array(_room_center(base.rooms[target_room]), dtype=np.float64)
    direction = room_c - door_c
    norm = np.linalg.norm(direction)
    if norm > 1e-6:
        direction /= norm

    epsilon = max(base.success_threshold * DOOR_EPSILON_MULT, 0.3)
    past_door = door_c + direction * epsilon
    return past_door, target_room

def _find_past_door_goal(base, param_xy):
    door_center, door_idx = _find_nearest_door(base, param_xy)
    if door_center is None:
        return np.asarray(param_xy, dtype=np.float64), None
    return _past_door_goal(base, door_idx)

def _get_door_between_rooms(base, room_a, room_b):
    for di, (ra, rb) in enumerate(base.door_connections):
        if (ra == room_a and rb == room_b) or (ra == room_b and rb == room_a):
            return di
    return None

# ── Helpers ────────────────────────────────────────────────────────────────────

def rect_contains(room, point, eps=1e-6):
    (x_lo, y_lo), (x_hi, y_hi) = room
    return (x_lo - eps <= point[0] <= x_hi + eps and
            y_lo - eps <= point[1] <= y_hi + eps)

def point_in_some_room(base, p):
    return any(rect_contains(r, p) for r in base.rooms)

def room_dims(room):
    (x_lo, y_lo), (x_hi, y_hi) = room
    return x_hi - x_lo, y_hi - y_lo

# ── Test runner ────────────────────────────────────────────────────────────────

PASS = "  PASS"
FAIL = "  FAIL"
WARN = "  WARN"

def run_tests(seed=42, n_episodes=20):
    results = []

    print(f"\n{'='*60}")
    print(f"Running door logic diagnostics over {n_episodes} episodes (seed={seed})")
    print(f"{'='*60}\n")

    env = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)

    # ── Test 1: _past_door_goal lands inside a room ────────────────────────────
    print("TEST 1: _past_door_goal point lands inside some room")
    failures = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        base = env  # Nav2DRoomsEnv8RoomProcUnseen IS the base env here

        for door_idx in range(len(base.doors)):
            past_door, target_room = _past_door_goal(base, door_idx)
            in_room = point_in_some_room(base, past_door)
            if not in_room:
                failures.append({
                    "ep": ep,
                    "door_idx": door_idx,
                    "door": base.doors[door_idx],
                    "past_door": past_door,
                    "epsilon": max(base.success_threshold * DOOR_EPSILON_MULT, 0.3),
                    "target_room": target_room,
                    "target_room_bounds": base.rooms[target_room] if target_room is not None else None,
                })

    if not failures:
        print(f"{PASS} — all {n_episodes} episodes, all doors")
    else:
        print(f"{FAIL} — {len(failures)} failures:")
        for f in failures[:5]:
            print(f"    ep={f['ep']} door_idx={f['door_idx']} door={f['door']}")
            print(f"    past_door={f['past_door']} epsilon={f['epsilon']:.3f}")
            print(f"    target_room={f['target_room']} bounds={f['target_room_bounds']}")
    results.append(("_past_door_goal in room", len(failures) == 0))

    # ── Test 2: target_room is on OTHER side of door from robot ───────────────
    print("\nTEST 2: target_room_idx is on the other side of the door from the robot")
    failures = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        base = env
        robot_room = base._room_index_of_point(base._state)

        for door_idx in range(len(base.doors)):
            ra, rb = base.door_connections[door_idx]
            # Door must connect to robot's room
            if robot_room not in (ra, rb):
                continue
            _, target_room = _past_door_goal(base, door_idx)
            expected_other = rb if ra == robot_room else ra
            if target_room != expected_other:
                failures.append({
                    "ep": ep,
                    "door_idx": door_idx,
                    "robot_room": robot_room,
                    "ra": ra, "rb": rb,
                    "got_target_room": target_room,
                    "expected": expected_other,
                })

    if not failures:
        print(f"{PASS}")
    else:
        print(f"{FAIL} — {len(failures)} failures:")
        for f in failures[:5]:
            print(f"    {f}")
    results.append(("target_room is other side", len(failures) == 0))

    # ── Test 3: epsilon push stays within target room bounds ──────────────────
    print("\nTEST 3: past_door point is within target room bounds (epsilon not too large)")
    warnings = []
    failures = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        base = env
        epsilon = max(base.success_threshold * DOOR_EPSILON_MULT, 0.3)

        for door_idx in range(len(base.doors)):
            past_door, target_room = _past_door_goal(base, door_idx)
            if target_room is None or target_room >= len(base.rooms):
                continue
            t_room = base.rooms[target_room]
            in_target = rect_contains(t_room, past_door)
            w, h = room_dims(t_room)

            if not in_target:
                if point_in_some_room(base, past_door):
                    # Landed in a different room — warn
                    warnings.append({
                        "ep": ep, "door_idx": door_idx,
                        "past_door": past_door,
                        "target_room": target_room,
                        "target_room_bounds": t_room,
                        "room_dims": (w, h),
                        "epsilon": epsilon,
                        "note": "landed in different room",
                    })
                else:
                    failures.append({
                        "ep": ep, "door_idx": door_idx,
                        "past_door": past_door,
                        "target_room": target_room,
                        "target_room_bounds": t_room,
                        "room_dims": (w, h),
                        "epsilon": epsilon,
                        "note": "landed outside all rooms",
                    })

    if not failures and not warnings:
        print(f"{PASS}")
    else:
        if warnings:
            print(f"{WARN} — {len(warnings)} points landed in a different room than target:")
            for w in warnings[:3]:
                print(f"    ep={w['ep']} door={w['door_idx']} room_dims={w['room_dims']} "
                      f"epsilon={w['epsilon']:.3f} past_door={w['past_door']}")
        if failures:
            print(f"{FAIL} — {len(failures)} points landed outside all rooms:")
            for f in failures[:3]:
                print(f"    ep={f['ep']} door={f['door_idx']} room_dims={f['room_dims']} "
                      f"epsilon={f['epsilon']:.3f} past_door={f['past_door']}")
    results.append(("epsilon within target room", not failures))

    # ── Test 4: _find_nearest_door from room centers picks an adjacent door ───
    print("\nTEST 4: _find_nearest_door from room center picks a door connected to that room")
    failures = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        base = env

        for ri, room in enumerate(base.rooms):
            cx, cy = _room_center(room)
            param_xy = np.array([cx, cy], dtype=np.float64)
            _, door_idx = _find_nearest_door(base, param_xy)
            if door_idx is None:
                continue
            ra, rb = base.door_connections[door_idx]
            connected_to_room = (ra == ri or rb == ri)
            if not connected_to_room:
                failures.append({
                    "ep": ep,
                    "room_idx": ri,
                    "param_xy": param_xy,
                    "snapped_door_idx": door_idx,
                    "door_connects": (ra, rb),
                    "note": "snapped to door not connected to this room",
                })

    if not failures:
        print(f"{PASS}")
    else:
        print(f"{WARN} — {len(failures)} cases where nearest door not connected to queried room:")
        for f in failures[:5]:
            print(f"    ep={f['ep']} room={f['room_idx']} door_connects={f['door_connects']}")
        # This is a warning not a hard failure — HL may still find a valid path
    results.append(("nearest door from room center is connected", len(failures) == 0))

    # ── Detect which module to import ─────────────────────────────────────────
    import importlib
    _mod = None
    for candidate in [
        "opentamp.baselines.options_baseline",
        "opentamp.baselines.lof_baseline",
        "opentamp.baselines.options_baseline_v2",
    ]:
        try:
            _mod = importlib.import_module(candidate)
            print(f"\n(Using module: {candidate} for tests 5-8)")
            break
        except ImportError:
            continue
    if _mod is None:
        print("\nSKIP tests 5-8 — could not import any options baseline module")
        for name in ["OptionRewardWrapper goal valid", "is_option_done room crossing",
                     "is_success in info dict", "terminated on option_done"]:
            results.append((name, None))
    else:
        OptionRewardWrapper = _mod.OptionRewardWrapper
        OptionGoalAugmentationWrapper = _mod.OptionGoalAugmentationWrapper

        # ── Test 5: OptionRewardWrapper reset sets valid _option_goal ─────────
        print("\nTEST 5: OptionRewardWrapper.reset() for option 1 sets _option_goal inside a room")
        failures = []
        for ep in range(n_episodes):
            base_env = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
            wrapped = OptionRewardWrapper(base_env, option_id=1)
            wrapped = OptionGoalAugmentationWrapper(wrapped)
            obs, _ = wrapped.reset(seed=seed + ep)

            e = wrapped
            while e is not None:
                if isinstance(e, OptionRewardWrapper):
                    break
                e = getattr(e, "env", None)

            goal = getattr(e, "_option_goal", None)
            if goal is None:
                failures.append({"ep": ep, "note": "_option_goal is None"})
            elif not point_in_some_room(base_env, goal):
                failures.append({"ep": ep, "goal": goal, "note": "goal not in any room"})

        if not failures:
            print(f"{PASS}")
        else:
            print(f"{FAIL} — {len(failures)} failures:")
            for f in failures[:3]:
                print(f"    {f}")
        results.append(("OptionRewardWrapper option1 goal valid", len(failures) == 0))

        # ── Test 6: is_option_done fires on room crossing ─────────────────────
        print("\nTEST 6: is_option_done() fires True once robot is in target_room_idx")
        successes = 0
        attempts = 0
        for ep in range(n_episodes):
            base_env = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
            wrapped = OptionRewardWrapper(base_env, option_id=1)
            obs, _ = wrapped.reset(seed=seed + ep)

            e = wrapped
            while e is not None:
                if isinstance(e, OptionRewardWrapper):
                    break
                e = getattr(e, "env", None)

            target_room = getattr(e, "target_room_idx", None)
            if target_room is None:
                continue
            attempts += 1

            t_room = base_env.rooms[target_room]
            cx, cy = _room_center(t_room)
            base_env._state = np.array([cx, cy], dtype=np.float64)

            done = e.is_option_done()
            if done:
                successes += 1
            else:
                print(f"  {FAIL} ep={ep}: robot at room center [{cx:.2f},{cy:.2f}] "
                      f"is_option_done()=False (target_room={target_room}, "
                      f"actual_room={base_env._room_index_of_point(base_env._state)})")

        if attempts == 0:
            print(f"  SKIP — no valid target rooms found")
        elif successes == attempts:
            print(f"{PASS} — {successes}/{attempts}")
        else:
            print(f"{FAIL} — {successes}/{attempts} fired correctly")
        results.append(("is_option_done room crossing", successes == attempts if attempts > 0 else None))

        # ── Test 7: is_success set in info dict on option_done ────────────────
        print("\nTEST 7: info['is_success'] is set in OptionRewardWrapper.step() on completion")
        found_is_success = []
        missing_is_success = []
        for ep in range(n_episodes):
            base_env = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
            wrapped = OptionRewardWrapper(base_env, option_id=1)
            wrapped = OptionGoalAugmentationWrapper(wrapped)
            obs, _ = wrapped.reset(seed=seed + ep)

            # Find OptionRewardWrapper and teleport to target room to force option_done
            e = wrapped
            while e is not None:
                if isinstance(e, OptionRewardWrapper):
                    break
                e = getattr(e, "env", None)

            target_room = getattr(e, "target_room_idx", None)
            if target_room is None:
                continue

            t_room = base_env.rooms[target_room]
            cx, cy = _room_center(t_room)
            base_env._state = np.array([cx, cy], dtype=np.float64)

            # Take a null step to get info dict
            act = np.zeros(2, dtype=np.float32)
            _, _, _, _, info = wrapped.step(act)

            if "is_success" in info:
                found_is_success.append(ep)
            else:
                missing_is_success.append(ep)

        if not missing_is_success:
            print(f"{PASS} — is_success present in info on {len(found_is_success)} episodes")
        else:
            print(f"{FAIL} — is_success MISSING from info on {len(missing_is_success)}/{n_episodes} episodes")
            print(f"  info keys present: checking one example...")
            # Show what keys are actually in info
            base_env = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
            wrapped2 = OptionRewardWrapper(base_env, option_id=1)
            wrapped2 = OptionGoalAugmentationWrapper(wrapped2)
            wrapped2.reset(seed=seed)
            _, _, _, _, sample_info = wrapped2.step(np.zeros(2, dtype=np.float32))
            print(f"  actual info keys: {list(sample_info.keys())}")
        results.append(("is_success in info dict", len(missing_is_success) == 0))

        # ── Test 8: terminated=True fires on option_done ──────────────────────
        print("\nTEST 8: terminated=True when option_done fires")
        term_correct = 0
        term_attempts = 0
        for ep in range(n_episodes):
            base_env = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
            wrapped = OptionRewardWrapper(base_env, option_id=1)
            wrapped = OptionGoalAugmentationWrapper(wrapped)
            obs, _ = wrapped.reset(seed=seed + ep)

            e = wrapped
            while e is not None:
                if isinstance(e, OptionRewardWrapper):
                    break
                e = getattr(e, "env", None)

            target_room = getattr(e, "target_room_idx", None)
            if target_room is None:
                continue
            term_attempts += 1

            t_room = base_env.rooms[target_room]
            cx, cy = _room_center(t_room)
            base_env._state = np.array([cx, cy], dtype=np.float64)

            act = np.zeros(2, dtype=np.float32)
            _, _, terminated, _, info = wrapped.step(act)

            if terminated:
                term_correct += 1
            else:
                print(f"  {FAIL} ep={ep}: option_done={info.get('option_done')} "
                      f"but terminated=False")

        if term_attempts == 0:
            print("  SKIP")
        elif term_correct == term_attempts:
            print(f"{PASS} — {term_correct}/{term_attempts}")
        else:
            print(f"{FAIL} — only {term_correct}/{term_attempts} terminated correctly")
        results.append(("terminated on option_done", term_correct == term_attempts if term_attempts > 0 else None))

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for name, result in results:

        if result is True:
            status = "PASS"
        elif result is False:
            status = "FAIL"
        else:
            status = "SKIP"
        print(f"  [{status:4s}] {name}")
    print()


def rollout_sanity(seed=42, n_episodes=20):
    from opentamp.baselines.options_baseline import OptionRewardWrapper, OptionGoalAugmentationWrapper

    print(f"\n{'='*60}")
    print("ROLLOUT SANITY: option 1 random-action rollout")
    print(f"{'='*60}")
    early_terms = 0
    ep_lens = []
    max_displacements = []

    for ep in range(n_episodes):
        base_env = Nav2DRoomsEnv8RoomProcUnseen(obs_size=64)
        wrapped = OptionRewardWrapper(base_env, option_id=1)
        wrapped = OptionGoalAugmentationWrapper(wrapped)
        obs, _ = wrapped.reset(seed=seed + ep)

        start_pos = base_env._state.copy()
        max_disp = 0.0

        for step in range(300):
            act = np.random.uniform(-1, 1, size=2).astype(np.float32)
            obs, rew, term, trunc, info = wrapped.step(act)
            disp = float(np.linalg.norm(base_env._state - start_pos))
            if disp > max_disp:
                max_disp = disp
            if term or trunc:
                ep_lens.append(step + 1)
                if info.get("option_done"):
                    early_terms += 1
                break
        else:
            ep_lens.append(300)
        max_displacements.append(max_disp)

    print(f"  early terminations (option_done): {early_terms}/{n_episodes}")
    print(f"  mean ep length: {np.mean(ep_lens):.1f}  (near 300 = agent never reaches door)")
    print(f"  mean max displacement from start: {np.mean(max_displacements):.3f} world units")
    print(f"  ep lengths: {ep_lens}")
    if early_terms == 0:
        print("\n  *** LIKELY BUG: agent never reaches door under random actions.")
        print("  *** Check _rescale_action -- effective step size may be too small.")
        tmp = Nav2DRoomsEnv8RoomProcUnseen()
        print(f"  *** success_threshold={tmp.success_threshold}, "
              f"mean max displacement={np.mean(max_displacements):.3f}")


if __name__ == "__main__":
    run_tests(seed=42, n_episodes=20)
    rollout_sanity(seed=42, n_episodes=20)