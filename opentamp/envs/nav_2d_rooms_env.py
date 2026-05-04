"""
2D navigation domain with room-based maps and doors.

Map is defined by:
- rooms: list of ((x_lo, y_lo), (x_hi, y_hi)) axis-aligned rectangles
- doors: list of ((x_lo, y_lo), (x_hi, y_hi)) axis-aligned intervals (openings in walls)

Default: two rooms (2.5,4.5)-(6.5,8.5) and (6.5,4.5)-(10.5,8.5), door at (6.5,5.75)-(6.5,6.25).

Observation: concatenation of [room-centered ego map, world-centered map view].
Left: 5x5 room-centered view (swaps when agent changes rooms), view circle in faint yellow clipped to the current room. Right: fixed world map.
"""

from __future__ import annotations

from collections import deque
import secrets
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# For waypoint_reward: belief-based search path (ported from nav_2d_domain_belief/plan_logic)
BELIEF_RADIUS = 2.0
POSSIBLE_LOC_THRESHOLD = 0.5  # max distance from belief particle to a possible_location to count as valid
POSSIBLE_LOCATION_MIN_SEPARATION = 0.75
# Min clearance from obstacle circle edge to any door opening segment (nav / manipulation obstacles).
DOOR_OBSTACLE_CLEARANCE = 1.0
# Min center-to-center distance from initial robot pose and target to any obstacle at reset.
SPAWN_TARGET_OBSTACLE_MIN_DIST = 1.0
# Min center-to-center distance between two spawned obstacle centers at reset.
OBSTACLE_SPAWN_MIN_SEPARATION = 1.0
# Colored goal markers used after the hidden target's color is observed.
NUM_VISIBLE_COLOR_LOCATIONS = 3
VISIBLE_LOCATION_TERMINATION_RADIUS = 0.5
VISIBLE_LOCATION_WARN_RADIUS = 1.0
VISIBLE_LOCATION_WARN_PENALTY = -5.0
VISIBLE_LOCATION_INCORRECT_TARGET_PENALTY = -10.0
VISIBLE_LOCATION_DOOR_VANTAGE_CLEARANCE = 1.0
# Third action dimension (commit) must exceed this to register at a visible goal.
VISIBLE_GOAL_COMMIT_THRESHOLD = 0.5
PRIOR_PARTICLE_COUNT = 5000


# Lazy pygame init on first render (pygame-ce recommended for optimizations)
_pygame_inited = False


def _ensure_pygame():
    global _pygame_inited
    if not _pygame_inited:
        import os
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless
        import pygame
        pygame.init()
        _pygame_inited = True


def _surface_to_array(screen):
    """Zero-copy view via get_view('3'), then copy to release lock. Returns (H, W, 3) uint8."""
    view = screen.get_view("3")  # (W, H, 3) RGB
    arr = np.asarray(view, dtype=np.uint8).transpose((1, 0, 2)).copy()
    return np.clip(arr, 0, 255).astype(np.uint8)


# World size for procedural generation (15x15)
WORLD_SIZE = 10.0
MAP_CENTER = 5.0  # used for default rooms spawn
MAP_VIEW_EXTENT = 10.0  # world-centered map view shows full 10x10 world
EGO_MAP_EXTENT = 5.0  # room-centered ego map view extent (5x5 world units, zoomed on current room)

# One-time success bonus when target is reached (withheld if wall hit before target seen)
SUCCESS_BONUS = 10.0

# Default map: two rooms, one door, centered around (7.5,7.5)
# Rooms in [2.5,10.5] x [4.5,8.5]; (7.5,7.5) inside second room
DEFAULT_ROOMS = [
    ((2.5, 4.5), (6.5, 8.5)),
    ((6.5, 4.5), (10.5, 8.5)),
]
DEFAULT_DOORS = [
    ((6.5, 5.75), (6.5, 6.25)),  # vertical door at x=6.5 (0.5 wide along y, was 1.0)
]


# Procedural gen bounds: [0, 15] x [0, 15]
_MAP_CANVAS_LO = 0.0
_MAP_CANVAS_HI = WORLD_SIZE

_PROC_DOOR_WIDTH = 1.0
_PROC_MIN_DIM, _PROC_MAX_DIM = 2, 4


def _sample_single_room_placement(rng, rooms, w, h, max_placement_attempts):
    """
    Try to attach one new room (dims w x h) to the current partial layout.
    Returns ((nx_lo, ny_lo), (nx_hi, ny_hi)), door) or None.
    """
    if len(rooms) == 0:
        return None
    all_lo = np.min([r[0] for r in rooms], axis=0)
    all_hi = np.max([r[1] for r in rooms], axis=0)

    for _ in range(max_placement_attempts):
        parent_idx = int(rng.integers(0, len(rooms)))
        parent = rooms[parent_idx]
        (px_lo, py_lo), (px_hi, py_hi) = parent
        edge = int(rng.integers(0, 4))  # 0=right, 1=left, 2=top, 3=bottom

        if edge == 0:  # attach to right of parent
            nx_lo, nx_hi = px_hi, px_hi + w
            if nx_hi > _MAP_CANVAS_HI:
                continue
            if py_hi - py_lo < _PROC_DOOR_WIDTH or py_lo + _PROC_DOOR_WIDTH - h >= py_hi - _PROC_DOOR_WIDTH:
                continue
            ny_lo = float(rng.uniform(py_lo + _PROC_DOOR_WIDTH - h, py_hi - _PROC_DOOR_WIDTH))
            ny_hi = ny_lo + h
            if ny_lo < _MAP_CANVAS_LO or ny_hi > _MAP_CANVAS_HI:
                continue
            overlap = (max(py_lo, ny_lo), min(py_hi, ny_hi))
            if overlap[1] - overlap[0] < _PROC_DOOR_WIDTH:
                continue
            door_y = float(rng.uniform(overlap[0], overlap[1] - _PROC_DOOR_WIDTH))
            door = ((px_hi, door_y), (px_hi, door_y + _PROC_DOOR_WIDTH))
        elif edge == 1:  # attach to left of parent
            nx_lo, nx_hi = px_lo - w, px_lo
            if nx_lo < _MAP_CANVAS_LO:
                continue
            if py_hi - py_lo < _PROC_DOOR_WIDTH or py_lo + _PROC_DOOR_WIDTH - h >= py_hi - _PROC_DOOR_WIDTH:
                continue
            ny_lo = float(rng.uniform(py_lo + _PROC_DOOR_WIDTH - h, py_hi - _PROC_DOOR_WIDTH))
            ny_hi = ny_lo + h
            if ny_lo < _MAP_CANVAS_LO or ny_hi > _MAP_CANVAS_HI:
                continue
            overlap = (max(py_lo, ny_lo), min(py_hi, ny_hi))
            if overlap[1] - overlap[0] < _PROC_DOOR_WIDTH:
                continue
            door_y = float(rng.uniform(overlap[0], overlap[1] - _PROC_DOOR_WIDTH))
            door = ((px_lo, door_y), (px_lo, door_y + _PROC_DOOR_WIDTH))
        elif edge == 2:  # attach to top of parent
            ny_lo, ny_hi = py_hi, py_hi + h
            if ny_hi > _MAP_CANVAS_HI:
                continue
            if px_hi - px_lo < _PROC_DOOR_WIDTH or px_lo + _PROC_DOOR_WIDTH - w >= px_hi - _PROC_DOOR_WIDTH:
                continue
            nx_lo = float(rng.uniform(px_lo + _PROC_DOOR_WIDTH - w, px_hi - _PROC_DOOR_WIDTH))
            nx_hi = nx_lo + w
            if nx_lo < _MAP_CANVAS_LO or nx_hi > _MAP_CANVAS_HI:
                continue
            overlap = (max(px_lo, nx_lo), min(px_hi, nx_hi))
            if overlap[1] - overlap[0] < _PROC_DOOR_WIDTH:
                continue
            door_x = float(rng.uniform(overlap[0], overlap[1] - _PROC_DOOR_WIDTH))
            door = ((door_x, py_hi), (door_x + _PROC_DOOR_WIDTH, py_hi))
        else:  # edge == 3, attach to bottom of parent
            ny_lo, ny_hi = py_lo - h, py_lo
            if ny_lo < _MAP_CANVAS_LO:
                continue
            if px_hi - px_lo < _PROC_DOOR_WIDTH or px_lo + _PROC_DOOR_WIDTH - w >= px_hi - _PROC_DOOR_WIDTH:
                continue
            nx_lo = float(rng.uniform(px_lo + _PROC_DOOR_WIDTH - w, px_hi - _PROC_DOOR_WIDTH))
            nx_hi = nx_lo + w
            if nx_lo < _MAP_CANVAS_LO or nx_hi > _MAP_CANVAS_HI:
                continue
            overlap = (max(px_lo, nx_lo), min(px_hi, nx_hi))
            if overlap[1] - overlap[0] < _PROC_DOOR_WIDTH:
                continue
            door_x = float(rng.uniform(overlap[0], overlap[1] - _PROC_DOOR_WIDTH))
            door = ((door_x, py_lo), (door_x + _PROC_DOOR_WIDTH, py_lo))

        new_room = ((nx_lo, ny_lo), (nx_hi, ny_hi))

        overlaps = False
        for j, other in enumerate(rooms):
            if j == parent_idx:
                continue
            if _rects_overlap_interior(new_room, other):
                overlaps = True
                break
        if overlaps:
            continue

        new_all_lo = np.minimum(all_lo, np.array([nx_lo, ny_lo]))
        new_all_hi = np.maximum(all_hi, np.array([nx_hi, ny_hi]))
        new_extent = new_all_hi - new_all_lo
        if new_extent[0] > WORLD_SIZE or new_extent[1] > WORLD_SIZE:
            continue

        return new_room, door

    return None


def _finalize_procgen_translate(rooms, doors):
    """Translate layout so min corner aligns to canvas origin; returns output (rooms_out, doors_out)."""
    all_lo = np.min([r[0] for r in rooms], axis=0)
    shift = -all_lo

    def transform(pt):
        return (pt[0] + shift[0] + _MAP_CANVAS_LO, pt[1] + shift[1] + _MAP_CANVAS_LO)

    rooms_out = []
    for (x_lo, y_lo), (x_hi, y_hi) in rooms:
        p0 = transform((x_lo, y_lo))
        p1 = transform((x_hi, y_hi))
        rooms_out.append((p0, p1))

    doors_out = []
    for (d0, d1) in doors:
        doors_out.append((transform(d0), transform(d1)))

    return rooms_out, doors_out


def _procedural_extend_with_backtrack(rng, rooms, doors, target_n, branches_per_level, inner_placement_tries):
    """
    Recursively add rooms until len(rooms)==target_n.
    At each depth, try up to `branches_per_level` independent (w,h)+placement samples;
    on failure, backtrack (return None) so the parent tries its next branch.
    """
    if len(rooms) == target_n:
        return rooms, doors
    for _ in range(branches_per_level):
        w = float(rng.integers(_PROC_MIN_DIM, _PROC_MAX_DIM + 1))
        h = float(rng.integers(_PROC_MIN_DIM, _PROC_MAX_DIM + 1))
        ext = _sample_single_room_placement(rng, rooms, w, h, inner_placement_tries)
        if ext is None:
            continue
        new_room, door = ext
        rooms_next = rooms + [new_room]
        doors_next = doors + [door]
        sub = _procedural_extend_with_backtrack(
            rng, rooms_next, doors_next, target_n, branches_per_level, inner_placement_tries
        )
        if sub is not None:
            return sub
    return None


def _procedural_generate_map_guaranteed(rng, min_rooms, max_rooms, branches_per_level=5, inner_placement_tries=40):
    """
    Sample n_rooms in [min_rooms, max_rooms] and build a full layout of exactly n_rooms.
    Uses recursive backtracking: at each level, up to `branches_per_level` random branches;
    each branch samples (w,h) then searches random attachments. Outer loop resamples n_rooms
    if the full tree fails (rare for feasible counts on the canvas).
    """
    outer_cap = 500
    for _ in range(outer_cap):
        n_rooms = int(rng.integers(min_rooms, max_rooms + 1))
        w0 = float(rng.integers(_PROC_MIN_DIM, _PROC_MAX_DIM + 1))
        h0 = float(rng.integers(_PROC_MIN_DIM, _PROC_MAX_DIM + 1))
        first = ((_MAP_CANVAS_LO, _MAP_CANVAS_LO), (_MAP_CANVAS_LO + w0, _MAP_CANVAS_LO + h0))
        extended = _procedural_extend_with_backtrack(
            rng, [first], [], n_rooms, branches_per_level, inner_placement_tries
        )
        if extended is not None:
            return _finalize_procgen_translate(extended[0], extended[1])
    raise RuntimeError(
        "procedural map: could not realize a full layout after many retries; "
        "check min/max room counts vs WORLD_SIZE."
    )


def _procedural_generate_map(rng, min_rooms, max_rooms):
    """
    Procedurally generate rooms and doors inside [0, 15] x [0, 15].
    Rooms are 2-4 units wide/tall. Returns (rooms, doors).
    May return fewer than sampled n_rooms if placement stalls (use guaranteed variant instead).
    """
    n_rooms = int(rng.integers(min_rooms, max_rooms + 1))
    rooms = []
    doors = []
    MAX_PLACEMENT_ATTEMPTS = 50

    for i in range(n_rooms):
        w = float(rng.integers(_PROC_MIN_DIM, _PROC_MAX_DIM + 1))
        h = float(rng.integers(_PROC_MIN_DIM, _PROC_MAX_DIM + 1))

        if i == 0:
            room = ((_MAP_CANVAS_LO, _MAP_CANVAS_LO), (_MAP_CANVAS_LO + w, _MAP_CANVAS_LO + h))
            rooms.append(room)
            continue

        ext = _sample_single_room_placement(rng, rooms, w, h, MAX_PLACEMENT_ATTEMPTS)
        if ext is None:
            break
        new_room, door = ext
        rooms.append(new_room)
        doors.append(door)

    return _finalize_procgen_translate(rooms, doors)


def _point_in_rect(p, rect):
    """Check if point p=(x,y) is inside rect ((x_lo,y_lo),(x_hi,y_hi))."""
    (x_lo, y_lo), (x_hi, y_hi) = rect
    return x_lo <= p[0] < x_hi and y_lo <= p[1] < y_hi


def _rect_contains_point(rect, p, eps=1e-6):
    """Check if rect contains point p (with small epsilon for boundaries)."""
    (x_lo, y_lo), (x_hi, y_hi) = rect
    return x_lo - eps <= p[0] <= x_hi + eps and y_lo - eps <= p[1] <= y_hi + eps


def _rects_overlap_interior(r1, r2, eps=1e-6):
    """True if the interiors of two axis-aligned rects overlap."""
    (x1_lo, y1_lo), (x1_hi, y1_hi) = r1
    (x2_lo, y2_lo), (x2_hi, y2_hi) = r2
    return (max(x1_lo, x2_lo) + eps < min(x1_hi, x2_hi) - eps and
            max(y1_lo, y2_lo) + eps < min(y1_hi, y2_hi) - eps)


def _door_on_edge(door, room, eps=1e-6):
    """
    Check if door lies on an edge of room.
    Door is axis-aligned: either vertical (x fixed) or horizontal (y fixed).
    Returns which edge: 'left','right','bottom','top' or None.
    """
    (dx0, dy0), (dx1, dy1) = door
    (rx_lo, ry_lo), (rx_hi, ry_hi) = room

    # Vertical door: x fixed
    if abs(dx0 - dx1) < eps:
        if abs(dx0 - rx_lo) < eps:  # left edge
            if ry_lo <= dy0 <= ry_hi and ry_lo <= dy1 <= ry_hi:
                return 'left'
        if abs(dx0 - rx_hi) < eps:  # right edge
            if ry_lo <= dy0 <= ry_hi and ry_lo <= dy1 <= ry_hi:
                return 'right'
        return None

    # Horizontal door: y fixed
    if abs(dy0 - dy1) < eps:
        if abs(dy0 - ry_lo) < eps:  # bottom edge
            if rx_lo <= dx0 <= rx_hi and rx_lo <= dx1 <= rx_hi:
                return 'bottom'
        if abs(dy0 - ry_hi) < eps:  # top edge
            if rx_lo <= dx0 <= rx_hi and rx_lo <= dx1 <= rx_hi:
                return 'top'
        return None

    return None


def _compute_walls_and_door_connections(rooms, doors):
    """
    From rooms and doors, compute:
    1. walls: list of ((x0,y0),(x1,y1)) line segments (excluding door openings)
    2. door_connections: list of (room_i, room_j) for each door
    """
    walls = []
    door_connections = []

    for di, door in enumerate(doors):
        (dx0, dy0), (dx1, dy1) = door
        connected = []
        for ri, room in enumerate(rooms):
            (rx_lo, ry_lo), (rx_hi, ry_hi) = room
            # Door center
            dc = ((dx0 + dx1) / 2, (dy0 + dy1) / 2)
            # Check if door midpoint is on room boundary (within small margin)
            if abs(dx0 - dx1) < 1e-6:  # vertical door
                if abs(dx0 - rx_lo) < 1e-6 or abs(dx0 - rx_hi) < 1e-6:
                    if ry_lo <= dc[1] <= ry_hi:
                        connected.append(ri)
            else:  # horizontal door
                if abs(dy0 - dy1) < 1e-6:
                    if abs(dy0 - ry_lo) < 1e-6 or abs(dy0 - ry_hi) < 1e-6:
                        if rx_lo <= dc[0] <= rx_hi:
                            connected.append(ri)
        if len(connected) >= 2:
            door_connections.append(tuple(connected[:2]))
        else:
            door_connections.append((connected[0], connected[0]) if connected else (0, 0))

    # Build wall segments: for each room edge, subtract door openings
    for ri, room in enumerate(rooms):
        (rx_lo, ry_lo), (rx_hi, ry_hi) = room
        edges = [
            ('bottom', (rx_lo, ry_lo), (rx_hi, ry_lo)),
            ('top', (rx_lo, ry_hi), (rx_hi, ry_hi)),
            ('left', (rx_lo, ry_lo), (rx_lo, ry_hi)),
            ('right', (rx_hi, ry_lo), (rx_hi, ry_hi)),
        ]
        for edge_name, (ex0, ey0), (ex1, ey1) in edges:
            gaps = []
            for di, door in enumerate(doors):
                which = _door_on_edge(door, room)
                if which != edge_name:
                    continue
                (d0, d1) = door
                if abs(d0[0] - d1[0]) < 1e-6:  # vertical door
                    lo, hi = min(d0[1], d1[1]), max(d0[1], d1[1])
                    gaps.append((lo, hi))
                else:
                    lo, hi = min(d0[0], d1[0]), max(d0[0], d1[0])
                    gaps.append((lo, hi))

            if not gaps:
                walls.append(((ex0, ey0), (ex1, ey1)))
            else:
                # Sort gaps and build segments
                if edge_name in ('bottom', 'top'):
                    gaps = sorted(gaps, key=lambda g: g[0])
                    prev = ex0
                    for (g_lo, g_hi) in gaps:
                        if prev < g_lo - 1e-6:
                            walls.append(((prev, ey0), (g_lo, ey1)))
                        prev = g_hi
                    if prev < ex1 - 1e-6:
                        walls.append(((prev, ey0), (ex1, ey1)))
                else:
                    gaps = sorted(gaps, key=lambda g: g[0])
                    prev = ey0
                    for (g_lo, g_hi) in gaps:
                        if prev < g_lo - 1e-6:
                            walls.append(((ex0, prev), (ex1, g_lo)))
                        prev = g_hi
                    if prev < ey1 - 1e-6:
                        walls.append(((ex0, prev), (ex1, ey1)))

    # Deduplicate wall segments (shared edges appear from both rooms)
    seen = set()
    walls_dedup = []
    for w in walls:
        (a, b) = w
        key = tuple(
            sorted([(round(a[0], 6), round(a[1], 6)), (round(b[0], 6), round(b[1], 6))])
        )
        if key not in seen:
            seen.add(key)
            walls_dedup.append(w)

    return walls_dedup, door_connections


def _point_to_segment_dist(p, a0, a1):
    """Distance from point p to segment (a0,a1)."""
    p, a0, a1 = np.asarray(p), np.asarray(a0), np.asarray(a1)
    d = a1 - a0
    seg_len = np.dot(d, d) + 1e-12
    t = np.clip(np.dot(p - a0, d) / seg_len, 0, 1)
    closest = a0 + t * d
    return float(np.linalg.norm(p - closest))


def _seg_seg_distance(a0, a1, b0, b1, n_sample=8):
    """Min distance between segments (a0,a1) and (b0,b1) via sampling."""
    a0, a1, b0, b1 = np.asarray(a0), np.asarray(a1), np.asarray(b0), np.asarray(b1)
    best = float("inf")
    for i in range(n_sample + 1):
        s = i / n_sample
        pt = a0 + s * (a1 - a0)
        best = min(best, _point_to_segment_dist(pt, b0, b1))
    return best


def _heuristic_dist_rooms(pos, target, rooms, doors, door_connections):
    """
    Heuristic distance from pos to target accounting for doors and room geometry.
    Uses Dijkstra on a small graph: pos, target, and door centers.
    Same room -> Euclidean; else shortest path through doors.
    """
    pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    def room_of(p):
        for ri, room in enumerate(rooms):
            if _rect_contains_point(room, p):
                return ri
        return None

    def door_center(d):
        (d0, d1) = d
        return ((d0[0] + d1[0]) / 2, (d0[1] + d1[1]) / 2)

    r_pos = room_of(pos)
    r_targ = room_of(target)
    if r_pos is None or r_targ is None:
        return float(np.linalg.norm(target - pos))
    if r_pos == r_targ:
        return float(np.linalg.norm(target - pos))

    n_doors = len(doors)
    dc = [door_center(d) for d in doors]
    INF = 1e12

    # Dijkstra: 0=pos, 1=target, 2..n_doors+1=door centers
    dist = [INF] * (2 + n_doors)
    dist[0] = 0.0
    done = [False] * (2 + n_doors)

    def eucl(a, b):
        return float(np.linalg.norm(np.array(a) - np.array(b)))

    for _ in range(2 + n_doors):
        u = min((i for i in range(2 + n_doors) if not done[i]), key=lambda i: dist[i], default=-1)
        if u < 0 or dist[u] >= INF:
            break
        done[u] = True
        if u == 1:
            return dist[1]

        if u == 0:
            for di in range(n_doors):
                ri, rj = door_connections[di]
                if ri == r_pos or rj == r_pos:
                    d_new = dist[0] + eucl(pos, dc[di])
                    if d_new < dist[2 + di]:
                        dist[2 + di] = d_new
        elif u == 1:
            pass
        else:
            di = u - 2
            ri, rj = door_connections[di]
            if ri == r_targ or rj == r_targ:
                d_new = dist[u] + eucl(dc[di], target)
                if d_new < dist[1]:
                    dist[1] = d_new
            for dj in range(n_doors):
                if dj == di:
                    continue
                rj0, rj1 = door_connections[dj]
                shared = {ri, rj} & {rj0, rj1}
                if shared:
                    d_new = dist[u] + eucl(dc[di], dc[dj])
                    if d_new < dist[2 + dj]:
                        dist[2 + dj] = d_new

    return dist[1] if dist[1] < INF else float(np.linalg.norm(target - pos))


def _room_hop_distance(r_robot, r_targ, door_connections):
    """Min number of door crossings from robot room to target room. BFS on room graph."""
    if r_robot is None or r_targ is None:
        return 999
    if r_robot == r_targ:
        return 0
    adj = {}
    for ri, rj in door_connections:
        adj.setdefault(ri, set()).add(rj)
        adj.setdefault(rj, set()).add(ri)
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


def _shared_wall_center(ri, rj, rooms, eps=1e-6):
    """
    Return center of shared wall between two adjacent axis-aligned rooms.
    If rooms share no edge, return None.
    Used when two rooms are adjacent but have no door - treat entire wall as passage.
    """
    if ri is None or rj is None or ri == rj or ri >= len(rooms) or rj >= len(rooms):
        return None
    (x_lo, y_lo), (x_hi, y_hi) = rooms[ri]
    (x_lo2, y_lo2), (x_hi2, y_hi2) = rooms[rj]
    # Check which edge is shared
    if abs(x_hi - x_lo2) < eps and not (y_hi < y_lo2 - eps or y_lo > y_hi2 + eps):
        # ri right edge touches rj left edge
        y_overlap_lo = max(y_lo, y_lo2)
        y_overlap_hi = min(y_hi, y_hi2)
        return ((x_hi + x_lo2) / 2, (y_overlap_lo + y_overlap_hi) / 2)
    if abs(x_lo - x_hi2) < eps and not (y_hi < y_lo2 - eps or y_lo > y_hi2 + eps):
        # ri left edge touches rj right edge
        y_overlap_lo = max(y_lo, y_lo2)
        y_overlap_hi = min(y_hi, y_hi2)
        return ((x_lo + x_hi2) / 2, (y_overlap_lo + y_overlap_hi) / 2)
    if abs(y_hi - y_lo2) < eps and not (x_hi < x_lo2 - eps or x_lo > x_hi2 + eps):
        # ri top edge touches rj bottom edge
        x_overlap_lo = max(x_lo, x_lo2)
        x_overlap_hi = min(x_hi, x_hi2)
        return ((x_overlap_lo + x_overlap_hi) / 2, (y_hi + y_lo2) / 2)
    if abs(y_lo - y_hi2) < eps and not (x_hi < x_lo2 - eps or x_lo > x_hi2 + eps):
        # ri bottom edge touches rj top edge
        x_overlap_lo = max(x_lo, x_lo2)
        x_overlap_hi = min(x_hi, x_hi2)
        return ((x_overlap_lo + x_overlap_hi) / 2, (y_lo + y_hi2) / 2)
    return None


def _get_nearest_door_or_wall_on_path(pos, target, rooms, doors, door_connections):
    """
    Return (x, y) of the passage point (door center or shared wall center) nearest to pos
    on the path from pos to target. If pos and target are in same room, return None.
    When two rooms share a wall but have no door, use the center of that wall.
    """
    pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    def room_of(p):
        for ri, room in enumerate(rooms):
            if _rect_contains_point(room, p):
                return ri
        return None

    def door_center(d):
        (d0, d1) = d
        return np.array([(d0[0] + d1[0]) / 2, (d0[1] + d1[1]) / 2], dtype=np.float64)

    r_pos = room_of(pos)
    r_targ = room_of(target)
    if r_pos is None or r_targ is None:
        return None
    if r_pos == r_targ:
        return None

    n_rooms = len(rooms)
    n_doors = len(doors)
    dc = [door_center(d) for d in doors]

    # Build adjacency: door connections + adjacent rooms with no door (shared wall)
    adj = {}
    passage_center = {}  # (ri, rj) -> (x, y)
    for di, (ri, rj) in enumerate(door_connections):
        adj.setdefault(ri, {})[rj] = dc[di]
        adj.setdefault(rj, {})[ri] = dc[di]
        passage_center[(ri, rj)] = dc[di]
        passage_center[(rj, ri)] = dc[di]

    # Add adjacent rooms with no door - use shared wall center
    for ri in range(n_rooms):
        for rj in range(ri + 1, n_rooms):
            if (ri, rj) in passage_center:
                continue
            c = _shared_wall_center(ri, rj, rooms)
            if c is not None:
                c_arr = np.array(c, dtype=np.float64)
                adj.setdefault(ri, {})[rj] = c_arr
                adj.setdefault(rj, {})[ri] = c_arr
                passage_center[(ri, rj)] = c_arr
                passage_center[(rj, ri)] = c_arr

    # BFS from r_pos to r_targ, find first passage (neighbor of r_pos)
    q = deque([r_pos])
    seen = {r_pos}
    parent = {}
    while q:
        r = q.popleft()
        if r == r_targ:
            break
        for nb in adj.get(r, {}):
            if nb not in seen:
                seen.add(nb)
                parent[nb] = r
                q.append(nb)

    if r_targ not in parent:
        return None

    # Trace path from r_targ back to r_pos; first step from r_pos gives the passage
    path = []
    cur = r_targ
    while cur in parent:
        path.append((parent[cur], cur))
        cur = parent[cur]
    if not path:
        return None
    # path[-1] is (r_pos, next_room) - the first passage from pos
    ri, rj = path[-1]
    return passage_center.get((ri, rj), None)


class Nav2DRoomsEnv(gym.Env):
    """
    OpenAI Gym 2D navigation environment with rooms and doors.

    Map: rooms (axis-aligned rectangles) + doors (axis-aligned intervals).
    Robot navigates to reach a target object. Observation is a concatenation of
    agent-centered map (view circle highlighted) and world-centered map (fixed full extent).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    @staticmethod
    def ml_targ_from_belief(
        belief,
        robot_pos,
        rooms,
        doors,
        door_connections,
        map_diag,
        last_move=None,
        visited_room_indices=None,
        possible_locations=None,
        target_seen=False,
        true_target=None,
        prior_is_visited=None,
        visible_locations=None,
    ):
        """Pick best target from belief: minimize (room_swaps, dist_norm), then maximize local density
        count_norm (fraction of belief within BELIEF_RADIUS of the candidate). Uses heuristic path
        distance through rooms/doors. Room constraint: if robot's room has >5%
        of particles, only consider particles in that room. Single source of truth for plan_logic
        and waypoint_reward; call with beliefs dynamically constructed (e.g. unseen particles).

        When changing rooms (room swap): if visited_room_indices is provided and not all rooms have
        been visited, only consider particles in unvisited rooms.

        prior_is_visited: optional length-n list/array, True if that belief particle was already
        observed; those indices are skipped and density uses only non-visited particles.

        visible_locations: optional list/array of K goal positions; belief column 2 is a color
        index in 0..K-1. When set, the return value is the **visible goal location** for the
        winning particle's color, not the particle's (x, y) hypothesis.

        Eligibility: belief particles must be within POSSIBLE_LOC_THRESHOLD of an anchor.
        - When target_seen and true_target provided: use true_target as anchor (candidates around true target).
        - When possible_locations provided (target not seen): use possible_locations as anchors.
        - Otherwise: all particles eligible."""

        if belief is None or len(belief) == 0:
            return None
        belief = np.asarray(belief, dtype=np.float64)
        if belief.ndim == 1:
            belief = belief.reshape(1, -1)
        belief_xy = belief[:, :2]
        if belief.shape[1] < 3:
            belief_color_idxs = None
        else:
            belief_color_idxs = belief[:, 2]
        robot_pos = np.asarray(robot_pos, dtype=np.float64).flatten()[:2]
        n = len(belief)
        if map_diag < 1e-8:
            map_diag = 1.0

        def room_of(p):
            for ri, room in enumerate(rooms):
                if _rect_contains_point(room, p):
                    return ri
            return None

        robot_room_idx = room_of(robot_pos)
        particles_in_robot_room = None
        if robot_room_idx is not None and rooms:
            particles_in_robot_room = [
                i for i in range(n) if _rect_contains_point(rooms[robot_room_idx], belief_xy[i])
            ]
        frac_in_robot_room = len(particles_in_robot_room) / n if particles_in_robot_room else 0.0
        must_stay_in_room = frac_in_robot_room > 0.01

        # When swapping rooms: before every room is visited, restrict to unvisited rooms only
        restrict_to_unvisited = (
            not must_stay_in_room
            and visited_room_indices is not None
            and len(rooms) > 0
            and len(visited_room_indices) < len(rooms)
        )
        unvisited_rooms = None
        if restrict_to_unvisited:
            unvisited_rooms = set(range(len(rooms))) - set(visited_room_indices)
        true_target_xy = np.asarray(true_target, dtype=np.float64).flatten()[:2] if true_target is not None else None
        true_target_room_idx = room_of(true_target_xy) if true_target_xy is not None else None

        last_move = np.asarray(last_move, dtype=np.float64).flatten() if last_move is not None else np.zeros(2)
        n_last = np.linalg.norm(last_move) + 1e-9

        def heuristic_dist_to_robot(targ):
            if not rooms:
                return float(np.linalg.norm(targ - robot_pos))
            return _heuristic_dist_rooms(robot_pos, targ, rooms, doors, door_connections)

        # Eligibility anchors: when target_seen use true_target; else use possible_locations
        if target_seen and true_target_xy is not None:
            elig_arr = np.array([true_target_xy], dtype=np.float64)
            has_elig = True
        else:
            elig_arr = np.array(possible_locations, dtype=np.float64)[:, :2] if possible_locations else None
            has_elig = elig_arr is not None and len(elig_arr) > 0

        candidates = []
        prior_vis = None
        if prior_is_visited is not None and len(prior_is_visited) == n:
            prior_vis = np.asarray(prior_is_visited, dtype=bool)

        for i in range(n):
            if prior_vis is not None and prior_vis[i]:
                continue
            if has_elig:
                min_d = np.min(np.linalg.norm(elig_arr - belief_xy[i], axis=1))
                if min_d > POSSIBLE_LOC_THRESHOLD:
                    continue
            if must_stay_in_room and robot_room_idx is not None:
                if not _rect_contains_point(rooms[robot_room_idx], belief_xy[i]):
                    continue
            targ_room_idx = room_of(belief_xy[i])
            if restrict_to_unvisited and unvisited_rooms is not None and targ_room_idx not in unvisited_rooms:
                # Exception: if true target is in this visited room, allow candidates (we know target is there)
                # Add constraint: only allow hit here if the target has been seen 
                if true_target_room_idx != targ_room_idx or not target_seen:
                    continue
            room_swaps = _room_hop_distance(robot_room_idx, targ_room_idx, door_connections)
            dist_to_robot = heuristic_dist_to_robot(belief_xy[i])
            dist_norm = dist_to_robot / map_diag
            if prior_vis is not None:
                nv_mask = ~prior_vis
                n_nv = int(np.sum(nv_mask))
                if n_nv > 0:
                    belief_nv = belief_xy[nv_mask]
                    dists = np.linalg.norm(belief_nv - belief_xy[i], axis=1)
                    count_norm = np.sum(dists <= BELIEF_RADIUS / 4) / n_nv
                else:
                    count_norm = 0.0
            else:
                dists = np.linalg.norm(belief_xy - belief_xy[i], axis=1)
                count_norm = np.sum(dists <= BELIEF_RADIUS / 4) / n
            candidates.append((room_swaps, dist_norm - count_norm, i))
        if not candidates:
            if prior_vis is not None:
                for i in range(n):
                    if not prior_vis[i]:
                        return belief[i].copy()
            return belief[0].copy()
        # Prefer fewer door hops, shorter heuristic path, then higher local belief density
        candidates.sort(key=lambda x: (x[0], x[1]))
        best_idx = candidates[0][2]
        if (
            visible_locations is not None
            and len(visible_locations) > 0
            and belief_color_idxs is not None
        ):
            return belief[best_idx].copy()
        return belief[best_idx].copy()

    def __init__(
        self,
        rooms=None,
        doors=None,
        procgen_map_minnum=None,
        procgen_map_maxnum=None,
        procgen_guarantee_room_count=False,
        max_steps=250,
        view_range=2.0,
        img_size=128,
        obs_size=128,
        action_scale=1.0,
        movement_step_size=0.1,
        robot_radius=0.15,
        success_threshold=0.5,
        unseen_targ=True,
        ego_targ_visible_range=2.0,
        is_manipulation=False,
        num_obstacles=0,
        waypoint_reward=False,
        no_search_reward=False,
        wall_avoid=False,
        wall_warn_distance=0.5,
        seed=None,
    ):
        super().__init__()
        self.procgen_map_minnum = procgen_map_minnum
        self.procgen_map_maxnum = procgen_map_maxnum
        self.procgen_guarantee_room_count = bool(procgen_guarantee_room_count)
        self.unseen_targ = unseen_targ
        self.waypoint_reward = waypoint_reward
        self.no_search_reward = bool(no_search_reward)
        self.wall_avoid = wall_avoid
        # Penalty when robot center is within this distance of any wall segment (warning), not only on collision.
        self.wall_warn_distance = float(wall_warn_distance)
        self.is_manipulation = is_manipulation
        self.ego_targ_visible_range = ego_targ_visible_range
        self.num_obstacles = int(num_obstacles)
        # Radius for circular obstacles (manipulation: grabbable; navigation: immovable).
        self.obstacle_radius = 0.10
        self.rooms = rooms if rooms is not None else [tuple(r) for r in DEFAULT_ROOMS]
        self.doors = doors if doors is not None else [tuple(d) for d in DEFAULT_DOORS]
        self.max_steps = max_steps
        self.view_range = view_range
        self.img_size = img_size
        self.obs_size = obs_size
        self.action_scale = action_scale
        self.movement_step_size = movement_step_size
        self.robot_radius = robot_radius
        self.success_threshold = success_threshold

        self.walls, self.door_connections = _compute_walls_and_door_connections(
            self.rooms, self.doors
        )

        # World bounds from rooms (for sampling, collision, etc.)
        all_lo = np.min([r[0] for r in self.rooms], axis=0)
        all_hi = np.max([r[1] for r in self.rooms], axis=0)
        self.low_bound = np.array(all_lo, dtype=np.float64)
        self.high_bound = np.array(all_hi, dtype=np.float64)

        # Observation: 2 images at obs_size (downsampled)
        obs_pixels = 2 * (obs_size * obs_size * 3)
        self.observation_space = spaces.Box(
            low=0.0, high=255.0, shape=(obs_pixels,), dtype=np.float32
        )
        if is_manipulation:
            # [dx, dy, d_arm, d_elbow, d_gripper, grab] - gripper spins independently
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0, -1.0, -1.0, -1.0, 0.0]),
                high=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
                shape=(6,),
                dtype=np.float32,
            )
            self.arm_len_upper = 0.4
            self.arm_len_lower = 0.35
            self.object_radius = 0.12  # bigger object, slightly smaller than robot (0.15)
        else:
            # [dx, dy] in [-1,1], commit in [0,1]: must exceed VISIBLE_GOAL_COMMIT_THRESHOLD at a
            # visible goal to count success / penalties / episode end (color-goal task).
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0, 0.0]),
                high=np.array([1.0, 1.0, 1.0]),
                shape=(3,),
                dtype=np.float32,
            )

        self._state = None
        self._target = None
        self._object_pos = None  # object to pick (manipulation only)
        self._obstacle_positions = None  # list of (x,y) when num_obstacles > 0
        self._holding_obstacle_idx = None  # which obstacle held, or None
        self._possible_locations = None  # list of (x,y) when unseen_targ
        self._visible_locations = None  # three colored goal locations for unseen nav
        self._visible_location_colors = None  # RGB tuples matching visible locations
        self._target_color_idx = None  # which visible color the hidden target reveals
        self._true_visible_target = None  # visible location matching _target_color_idx
        # Wrong visible goal: VISIBLE_LOCATION_INCORRECT_TARGET_PENALTY at most once per index per episode.
        self._incorrect_visible_penalty_indices = set()
        self._arm_angle = 0.0
        self._elbow_angle = 0.0
        self._gripper_angle = 0.0
        self._holding = False
        self._step_count = 0
        self._np_random = None
        self._last_episode_success = False
        self._last_episode_final_dist = 0.0
        self._last_episode_steps_to_optimal_diff = 0.0
        self._last_episode_proportion_is_seen = 0.0
        self._curr_dist_to_target = 0.0
        self._min_dist_to_target = float("inf")  # minimum distance achieved this episode
        self._cached_heuristic_dist = None  # prev step's heuristic (nav only); avoids recompute
        self._doors_blocked = set()  # door names; symbolic DoorIsBlocked + replanning

        # Cached surfaces for efficiency
        self._screen_ego = None
        self._screen_full = None
        # Cached static geometry per episode (full map: floor, walls, prior)
        # Key: size -> pygame.Surface; invalidated on reset
        self._full_static_cache = {}
        # Ego map static layer per (size, room_idx); invalidated on reset, cache hit when room unchanged
        self._ego_static_cache = {}
        # Cached projection math and reusable alpha surfaces for rendering hot paths.
        self._full_projection_cache = {}
        self._ego_projection_cache = {}
        self._ego_room_clip_cache = {}
        self._ego_view_circle_cache = {}
        self._prior_brush_cache = {}
        self._full_room_overlay_cache = {}
        # Prior particles are (n, 3) when unseen_targ: x, y, color_idx.
        self._prior_particles = None
        self._prior_draw_sample = None  # (n_prior, 2) copy for drawing
        # Waypoint search path: built at episode start only when waypoint_reward (nav mode)
        self._waypoint_search_path = None  # list of (x,y) waypoints
        self._waypoint_path_tail = None  # tail distances for reward / optimal-step metric
        self._active_waypoint_idx = 0
        self._episode_start_state = None  # robot pos at episode start (for path length metric)
        self._step_at_success = None  # step count when first succeeded (for steps-to-optimal metric)

    def _target_obstacle_clearance_min(self):
        """Minimum center-to-center distance from robot / target to any obstacle at reset (nav)."""
        return float(
            max(SPAWN_TARGET_OBSTACLE_MIN_DIST, self.robot_radius + self.obstacle_radius + 0.05)
        )

    def _clear_render_caches(self):
        """Invalidate all render-related caches when map/priors/size-dependent state changes."""
        self._full_static_cache.clear()
        self._ego_static_cache.clear()
        self._full_projection_cache.clear()
        self._ego_projection_cache.clear()
        self._ego_room_clip_cache.clear()
        self._ego_view_circle_cache.clear()
        self._prior_brush_cache.clear()
        self._full_room_overlay_cache.clear()

    def _far_from_obstacles(self, pt, min_dist=None):
        """True if pt is at least min_dist from all circular obstacles."""
        if not self._obstacle_positions:
            return True
        md = float(min_dist) if min_dist is not None else self._target_obstacle_clearance_min()
        pt = np.asarray(pt, dtype=np.float64).flatten()[:2]
        return all(float(np.linalg.norm(pt - o)) >= md for o in self._obstacle_positions)

    def _min_dist_to_doors(self, pt):
        """Minimum Euclidean distance from pt to any door opening segment (axis-aligned)."""
        if not self.doors:
            return float("inf")
        pt = np.asarray(pt, dtype=np.float64).reshape(2)
        return min(
            _point_to_segment_dist(pt, np.asarray(d[0]), np.asarray(d[1])) for d in self.doors
        )

    def _obstacle_center_min_dist_to_doors(self):
        """Obstacle centers must be at least this far from door segments (edge clearance ~DOOR_OBSTACLE_CLEARANCE)."""
        return float(self.obstacle_radius + DOOR_OBSTACLE_CLEARANCE)

    def _sample_valid_position(self):
        """Sample a position inside some room."""
        room = self.rooms[self.np_random.integers(0, len(self.rooms))]
        (x_lo, y_lo), (x_hi, y_hi) = room
        margin = self.robot_radius + 0.1
        x = self.np_random.uniform(x_lo + margin, x_hi - margin)
        y = self.np_random.uniform(y_lo + margin, y_hi - margin)
        return np.array([x, y], dtype=np.float64)

    def _far_from_locations(self, pt, locations, min_dist):
        pt = np.asarray(pt, dtype=np.float64).flatten()[:2]
        return all(
            float(np.linalg.norm(pt - np.asarray(loc, dtype=np.float64).flatten()[:2])) >= min_dist
            for loc in locations
        )

    def _sample_possible_locations(self, n_possible, max_per_room=None):
        """Sample possible target locations with a minimum pairwise distance."""
        max_attempts = 500
        for _ in range(max_attempts):
            possible = []
            room_counts = {}
            for _ in range(n_possible):
                for _candidate_attempt in range(100):
                    p = self._sample_valid_position()
                    ri = self._room_index_of_point(p)
                    if max_per_room is not None and room_counts.get(ri, 0) >= max_per_room:
                        continue
                    if not self._far_from_locations(p, possible, POSSIBLE_LOCATION_MIN_SEPARATION):
                        continue
                    possible.append(tuple(p))
                    room_counts[ri] = room_counts.get(ri, 0) + 1
                    break
                else:
                    break
            if len(possible) == n_possible:
                return possible
        raise RuntimeError(
            "could not sample possible target locations with minimum separation "
            f"{POSSIBLE_LOCATION_MIN_SEPARATION}"
        )

    def _sample_possible_locations_distributed(self, n_possible, max_per_room=3):
        """Sample n_possible locations with at most max_per_room in any room."""
        return self._sample_possible_locations(n_possible, max_per_room=max_per_room)

    def _sample_visible_location_colors(self):
        """Pick three high-contrast non-orange colors for final visible goals."""
        palette = [
            (50, 120, 255),   # blue
            (70, 210, 120),   # green
            (185, 80, 235),   # purple
            (40, 210, 210),   # cyan
            (225, 70, 170),   # magenta
        ]
        idx = self._np_random.choice(len(palette), size=NUM_VISIBLE_COLOR_LOCATIONS, replace=False)
        return [palette[int(i)] for i in idx]

    def _sample_visible_locations(self, avoid_positions):
        """Sample visible colored goal locations with at most one per room."""
        visible = []
        avoid = [np.asarray(p, dtype=np.float64).flatten()[:2] for p in avoid_positions]
        used_room_idxs = set()

        def _room_idx_for_point(pt):
            for room_idx, room in enumerate(self.rooms):
                if _rect_contains_point(room, pt):
                    return room_idx
            return None

        def _valid_visible_point(pt):
            room_idx = _room_idx_for_point(pt)
            if room_idx is None or room_idx in used_room_idxs:
                return False, room_idx
            far_from_avoid = all(
                float(np.linalg.norm(pt - np.asarray(a, dtype=np.float64)))
                >= VISIBLE_LOCATION_WARN_RADIUS
                for a in avoid + visible
            )
            if not far_from_avoid:
                return False, room_idx
            if not self._far_from_obstacles(pt):
                return False, room_idx
            if not self._far_from_door_vantages(pt, VISIBLE_LOCATION_DOOR_VANTAGE_CLEARANCE):
                return False, room_idx
            return True, room_idx

        for _ in range(NUM_VISIBLE_COLOR_LOCATIONS):
            for _attempt in range(300):
                p = self._sample_valid_position_avoiding(
                    avoid + visible,
                    min_dist=VISIBLE_LOCATION_WARN_RADIUS,
                )
                is_valid, room_idx = _valid_visible_point(p)
                if is_valid:
                    used_room_idxs.add(room_idx)
                    visible.append(p.copy())
                    break
            else:
                found = None
                found_room_idx = None
                for _fallback_attempt in range(2000):
                    q = self._sample_valid_position()
                    is_valid, room_idx = _valid_visible_point(q)
                    if is_valid:
                        found = q
                        found_room_idx = room_idx
                        break
                if found is None:
                    raise RuntimeError(
                        "could not sample visible location in an unused room away from "
                        "door vantages; check room geometry and clearance"
                    )
                used_room_idxs.add(found_room_idx)
                visible.append(found.copy())
        return visible

    def _door_vantage_points_for_door(self, door):
        """Two points 1.0 from door center each side, matching the planning formalism."""
        (d0, d1) = door
        (dx0, dy0), (dx1, dy1) = d0, d1
        cx = (dx0 + dx1) / 2.0
        cy = (dy0 + dy1) / 2.0
        half = 1.0
        if abs(dx1 - dx0) < 1e-8:
            return (np.array([cx + half, cy]), np.array([cx - half, cy]))
        return (np.array([cx, cy + half]), np.array([cx, cy - half]))

    def _far_from_door_vantages(self, pt, min_dist):
        """True if pt is at least min_dist from all symbolic door vantage points."""
        if not self.doors:
            return True
        pt = np.asarray(pt, dtype=np.float64).flatten()[:2]
        md = float(min_dist)
        for door in self.doors:
            for vp in self._door_vantage_points_for_door(door):
                if float(np.linalg.norm(pt - vp)) < md:
                    return False
        return True

    def _color_goal_task_enabled(self):
        return (
            not self.is_manipulation
            and self.unseen_targ
            and self._visible_locations is not None
            and self._true_visible_target is not None
        )

    def _active_nav_reward_target(self):
        if self._color_goal_task_enabled() and self._target_seen_this_episode:
            return self._true_visible_target
        return self._target

    def _nav_distance_reward_target(self):
        if self.no_search_reward and self._color_goal_task_enabled():
            return self._true_visible_target
        return self._active_nav_reward_target()

    def _visible_location_hit(self):
        if not self._color_goal_task_enabled():
            return None, float("inf")
        locs = np.asarray(self._visible_locations, dtype=np.float64)
        dists = np.linalg.norm(locs - self._state, axis=1)
        idx = int(np.argmin(dists))
        return idx, float(dists[idx])

    def _sample_valid_position_avoiding(
        self,
        avoid_positions,
        min_dist=0.5,
        min_door_dist=None,
        obstacle_pair_min_dist=None,
        n_spawn_avoid=None,
    ):
        """Sample position inside a room, avoiding positions in avoid_positions.

        If min_door_dist is set, also require that distance from pt to every door opening
        segment is at least min_door_dist (keeps immovable obstacles away from doorways).

        If obstacle_pair_min_dist and n_spawn_avoid are set, the first n_spawn_avoid entries
        use min_dist (robot / object / target clearance); any further entries (already-placed
        obstacles) use obstacle_pair_min_dist between obstacle centers.
        """
        max_iter = 500 if min_door_dist is not None else 100
        use_obs_sep = obstacle_pair_min_dist is not None and n_spawn_avoid is not None
        for _ in range(max_iter):
            p = self._sample_valid_position()
            ok = True
            if use_obs_sep:
                n_sa = int(n_spawn_avoid)
                osep = float(obstacle_pair_min_dist)
                for i, a in enumerate(avoid_positions):
                    req = float(min_dist) if i < n_sa else osep
                    if float(np.linalg.norm(p - np.asarray(a))) < req:
                        ok = False
                        break
            else:
                ok = all(float(np.linalg.norm(p - a)) >= float(min_dist) for a in avoid_positions)
            if not ok:
                continue
            if min_door_dist is not None and self._min_dist_to_doors(p) < float(min_door_dist):
                continue
            return p
        return self._sample_valid_position()

    def _point_in_some_room(self, p):
        for room in self.rooms:
            if _rect_contains_point(room, p):
                return True
        return False

    def _room_containing_point(self, p):
        """Return the room ((x_lo,y_lo),(x_hi,y_hi)) containing p, or None."""
        for room in self.rooms:
            if _rect_contains_point(room, p):
                return room
        return None

    def _room_index_of_point(self, p):
        """Return the room index containing p, or 0 if not found."""
        for ri, room in enumerate(self.rooms):
            if _rect_contains_point(room, p):
                return ri
        return 0

    def _sample_prior_particles_in_rooms(self, possible, n_particles=PRIOR_PARTICLE_COUNT, sigma=0.25):
        """Sample n_particles from possible locations.

        First two components are sampled as before; the third component is an
        independent color index in {0, 1, 2}.
        """
        means = np.array(possible, dtype=np.float64)
        all_in_room = []
        n_per_mean = n_particles // len(means) # oversample to get enough in-room
        for m in means:
            room = self._room_containing_point(m)
            if room is None:
                continue
            raw = self._np_random.normal(m, sigma, size=(n_per_mean, 2))
            for i in range(n_per_mean):
                if _rect_contains_point(room, raw[i]):
                    all_in_room.append(raw[i].copy())
        if len(all_in_room) == 0:
            # Fallback: clip to bounds (original behavior)
            particles = np.zeros((n_particles, 2), dtype=np.float64)
            for i in range(n_particles):
                m = means[self._np_random.integers(0, len(means))]
                particles[i] = self._np_random.normal(m, sigma)
            particles[:, 0] = np.clip(
                particles[:, 0], self.low_bound[0] + 0.05, self.high_bound[0] - 0.05
            )
            particles[:, 1] = np.clip(
                particles[:, 1], self.low_bound[1] + 0.05, self.high_bound[1] - 0.05
            )
            colors = self._np_random.integers(0, NUM_VISIBLE_COLOR_LOCATIONS, size=(n_particles, 1))
            return np.concatenate([particles, colors.astype(np.float64)], axis=1)
        all_in_room = np.array(all_in_room)
        idx = self._np_random.integers(0, len(all_in_room), size=n_particles)
        particles_xy = all_in_room[idx].copy()
        colors = self._np_random.integers(0, NUM_VISIBLE_COLOR_LOCATIONS, size=(n_particles, 1))
        return np.concatenate([particles_xy, colors.astype(np.float64)], axis=1)

    def _build_prior_draw_sample(self, locations):
        """Build draw sample: use locations directly when provided, else 50 farthest-apart particles."""
        if locations:
            return np.array([np.asarray(loc, dtype=np.float64).reshape(2) for loc in locations])
        return self._build_prior_draw_sample_from_particles()

    def _build_prior_draw_sample_from_particles(self):
        """Select 50 particles that are farthest apart (greedy farthest-point sampling) for visualization."""
        if self._prior_particles is None or len(self._prior_particles) == 0:
            return None
        n_select = min(50, len(self._prior_particles))
        pts = np.asarray(self._prior_particles, dtype=np.float64)[:, :2]
        # Greedy farthest-point sampling: start with random, then add point farthest from selected
        idx = self._np_random.integers(0, len(pts))
        selected = [idx]
        for _ in range(n_select - 1):
            # For each unselected point, min dist to any selected
            dists = np.min(
                np.linalg.norm(pts[np.newaxis, :, :] - pts[selected][:, np.newaxis, :], axis=2),
                axis=0,
            )
            dists[selected] = -1  # exclude already selected
            next_idx = int(np.argmax(dists))
            selected.append(next_idx)
        return pts[selected].copy()

    def _rect_in_ego_view(self, x_lo, y_lo, x_hi, y_hi):
        """True if rect overlaps ego view frustum (square centered on robot, half-size view_range)."""
        cx, cy = self._state[0], self._state[1]
        vx_lo, vx_hi = cx - self.view_range, cx + self.view_range
        vy_lo, vy_hi = cy - self.view_range, cy + self.view_range
        return not (x_hi < vx_lo or x_lo > vx_hi or y_hi < vy_lo or y_lo > vy_hi)

    def _segment_in_ego_view(self, p0, p1):
        """True if segment (p0,p1) intersects ego view frustum (uses segment bbox overlap)."""
        sx_lo, sx_hi = min(p0[0], p1[0]), max(p0[0], p1[0])
        sy_lo, sy_hi = min(p0[1], p1[1]), max(p0[1], p1[1])
        return self._rect_in_ego_view(sx_lo, sy_lo, sx_hi, sy_hi)

    def _compute_gripper_pos(self):
        """Gripper world position from arm state (manipulation only)."""
        elbow_x = self._state[0] + self.arm_len_upper * np.cos(self._arm_angle)
        elbow_y = self._state[1] + self.arm_len_upper * np.sin(self._arm_angle)
        gripper_x = elbow_x + self.arm_len_lower * np.cos(self._arm_angle + self._elbow_angle)
        gripper_y = elbow_y + self.arm_len_lower * np.sin(self._arm_angle + self._elbow_angle)
        return np.array([gripper_x, gripper_y], dtype=np.float64)

    def _arm_collides_with_walls(self, arm_angle=None, elbow_angle=None, base_pos=None, arm_radius=0.03):
        """Check if arm segments intersect walls. Uses current angles/base if not provided."""
        a1 = self._arm_angle if arm_angle is None else arm_angle
        a2 = self._elbow_angle if elbow_angle is None else elbow_angle
        base = self._state if base_pos is None else base_pos
        elbow = base + self.arm_len_upper * np.array([np.cos(a1), np.sin(a1)])
        gripper = elbow + self.arm_len_lower * np.array([np.cos(a1 + a2), np.sin(a1 + a2)])
        for (w0, w1) in self.walls:
            if _seg_seg_distance(base, elbow, np.array(w0), np.array(w1)) < arm_radius:
                return True
            if _seg_seg_distance(elbow, gripper, np.array(w0), np.array(w1)) < arm_radius:
                return True
        return False

    def _solve_ik(self, gripper_target):
        """Solve 2R IK: arm angles to place gripper at target. Returns (arm_angle, elbow_angle) or None."""
        d_vec = gripper_target - self._state
        d = np.linalg.norm(d_vec) + 1e-12
        L1, L2 = self.arm_len_upper, self.arm_len_lower
        if d > L1 + L2 - 1e-6 or d < abs(L1 - L2) + 1e-6:
            return None
        c2 = (d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        c2 = np.clip(c2, -1, 1)
        s2 = np.sqrt(max(0, 1 - c2 * c2))
        elbow_angle = np.arctan2(s2, c2)
        arm_angle = np.arctan2(d_vec[1], d_vec[0]) - np.arctan2(L2 * s2, L1 + L2 * c2)
        return (float(arm_angle), float(elbow_angle))

    def _wall_collides(self, p_from, p_to):
        """Check if movement from p_from to p_to comes within robot_radius of a wall.
        Uses AABB pre-filter to skip walls that cannot intersect the expanded segment."""
        # AABB of segment expanded by robot_radius
        x_lo = min(p_from[0], p_to[0]) - self.robot_radius
        x_hi = max(p_from[0], p_to[0]) + self.robot_radius
        y_lo = min(p_from[1], p_to[1]) - self.robot_radius
        y_hi = max(p_from[1], p_to[1]) + self.robot_radius
        for wall in self.walls:
            (w0, w1) = wall
            wx_lo, wx_hi = min(w0[0], w1[0]), max(w0[0], w1[0])
            wy_lo, wy_hi = min(w0[1], w1[1]), max(w0[1], w1[1])
            if x_hi < wx_lo or x_lo > wx_hi or y_hi < wy_lo or y_lo > wy_hi:
                continue
            dist = _seg_seg_distance(p_from, p_to, w0, w1)
            if dist < self.robot_radius:
                return True
        return False

    def _min_dist_point_to_walls(self, pos):
        """Minimum distance from point `pos` (robot center) to any wall segment."""
        pos = np.asarray(pos, dtype=np.float64)
        best = float("inf")
        for (w0, w1) in self.walls:
            d = _point_to_segment_dist(pos, w0, w1)
            if d < best:
                best = d
        return best if best < float("inf") else 0.0

    def _in_same_room(self, p1, p2):
        """Check if two points are in the same room (or connected via doors)."""
        p1 = np.asarray(p1, dtype=np.float64).flatten()[:2]
        p2 = np.asarray(p2, dtype=np.float64).flatten()[:2]
        for room in self.rooms:
            if _rect_contains_point(room, p1) and _rect_contains_point(room, p2):
                return True
        # Different rooms - could still be connected by door; for simplicity, different rooms
        return False

    def _heuristic_dist_to_target(self, pos, target):
        """Heuristic distance from pos to target, accounting for doors and room geometry."""
        return _heuristic_dist_rooms(
            np.asarray(pos, dtype=np.float64).flatten()[:2],
            np.asarray(target, dtype=np.float64).flatten()[:2],
            self.rooms, self.doors, self.door_connections
        )

    def _point_in_view_from(self, point, viewpoint):
        """True if point is within view_range of viewpoint AND in same room (walls block vision)."""
        point_xy = np.asarray(point, dtype=np.float64).flatten()[:2]
        viewpoint_xy = np.asarray(viewpoint, dtype=np.float64).flatten()[:2]
        if not self._in_same_room(point_xy, viewpoint_xy):
            return False
        return float(np.linalg.norm(point_xy - viewpoint_xy)) <= self.view_range

    def _build_waypoint_search_path(self):
        """Build belief-based waypoint path when waypoint_reward is enabled (reward, get_next_waypoint, metrics).
        Clears path state and returns immediately if waypoint_reward is False. Otherwise: (1) target seen at
        start -> path=[target]; (2) else iterate ml_targ_from_belief until target in view, then target."""
        if not self.waypoint_reward:
            self._waypoint_search_path = None
            self._waypoint_path_tail = None
            self._active_waypoint_idx = 0
            return
        if not self.unseen_targ or self._prior_particles is None or len(self._prior_particles) == 0:
            self._waypoint_search_path = [self._target.copy()]
            self._waypoint_path_tail = [0.0]
            self._active_waypoint_idx = 0
            return

        viewpoint = self._state.copy()
        n_particles = len(self._prior_particles)
        view_range_sq = self.view_range ** 2

        def _particle_visible(i):
            """Particle i is visible from viewpoint: same room and within view_range."""
            p_xy = self._prior_particles[i, :2]
            return (self._in_same_room(p_xy, viewpoint) and
                    np.sum((p_xy - viewpoint) ** 2) < view_range_sq)

        # Belief = particles not in view through the path (unseen)
        seen_mask = np.zeros(n_particles, dtype=bool)
        for i in range(n_particles):
            if _particle_visible(i):
                seen_mask[i] = True

        # (1) If target seen at start: concentrate to true target, path = [target]
        if self._point_in_view_from(self._target, viewpoint):
            self._waypoint_search_path = [self._target.copy()]
            self._waypoint_path_tail = [0.0]
            self._active_waypoint_idx = 0
            return

        # (2) Build path: iteratively pick next ml_targ from belief (unseen particles)
        map_diag = float(np.linalg.norm(self.high_bound - self.low_bound))
        if map_diag < 1e-8:
            map_diag = 1.0

        def _room_of(p):
            for ri, room in enumerate(self.rooms):
                if _rect_contains_point(room, p):
                    return ri
            return None

        visited_room_indices = set()
        if self._prior_is_visited is not None and len(self._prior_is_visited) == n_particles:
            for i, p in enumerate(self._prior_particles):
                if self._prior_is_visited[i]:
                    ri = _room_of(p[:2])
                    if ri is not None:
                        visited_room_indices.add(ri)

        path = []
        last_move = np.zeros(2)
        max_waypoints = 50  # cap to avoid infinite loops

        while len(path) < max_waypoints:
            unseen_idx = np.where(~seen_mask)[0]
            if (
                self._prior_is_visited is not None
                and len(self._prior_is_visited) == n_particles
            ):
                unseen_idx = np.array(
                    [j for j in unseen_idx if not self._prior_is_visited[j]],
                    dtype=np.int64,
                )
            if len(unseen_idx) == 0:
                break
            belief = self._prior_particles[unseen_idx]
            vloc = self._visible_locations if self._color_goal_task_enabled() else None
            next_wp = Nav2DRoomsEnv.ml_targ_from_belief(
                belief, viewpoint, self.rooms, self.doors, self.door_connections,
                map_diag, last_move,
                visited_room_indices=visited_room_indices if self._prior_is_visited is not None else None,
                possible_locations=self._possible_locations,
                visible_locations=vloc,
            )
            if next_wp is None:
                break
            # If target now in view from next_wp, we can go to target next
            if self._point_in_view_from(self._target, next_wp):
                path.append(next_wp.copy())
                path.append(self._target.copy())
                break
            path.append(next_wp.copy())
            ri = _room_of(next_wp)
            if ri is not None:
                visited_room_indices.add(ri)
            last_move = next_wp - viewpoint
            viewpoint = next_wp.copy()
            for i in range(n_particles):
                p_xy = self._prior_particles[i, :2]
                if self._in_same_room(p_xy, viewpoint) and np.sum((p_xy - viewpoint) ** 2) < view_range_sq:
                    seen_mask[i] = True

        if len(path) == 0 or np.linalg.norm(path[-1] - self._target) > 1e-6:
            path.append(self._target.copy())

        self._waypoint_search_path = path
        self._waypoint_path_tail = [0.0] * len(path)
        tail = 0.0
        for i in range(len(path) - 2, -1, -1):
            tail += float(np.linalg.norm(path[i + 1] - path[i]))
            self._waypoint_path_tail[i] = tail
        self._active_waypoint_idx = 0

    def _compute_waypoint_potential(self, pos, advance=True):
        """Compute waypoint progression potential at pos: dist_to_next_waypoint + tail_remaining.
        When advance=True, advances active_waypoint_idx when current waypoint is in view and reached.
        Lower potential = better progress. Returns float."""
        if (self._waypoint_search_path is None or len(self._waypoint_search_path) == 0 or
                self._waypoint_path_tail is None):
            return float(np.linalg.norm(pos - self._target))
        last_idx = len(self._waypoint_search_path) - 1
        idx = min(self._active_waypoint_idx, last_idx)
        curr_wp = self._waypoint_search_path[idx]
        in_view = self._point_in_view_from(curr_wp, pos)
        close = self._heuristic_dist_to_target(pos, curr_wp) < self.success_threshold
        if advance and in_view and close and idx < last_idx:
            self._active_waypoint_idx = idx + 1
            idx = self._active_waypoint_idx
        idx = min(self._active_waypoint_idx, last_idx)
        dist_to_next = self._heuristic_dist_to_target(pos, self._waypoint_search_path[idx])
        tail = self._waypoint_path_tail[idx]
        return dist_to_next + tail

    def get_next_waypoint(self):
        """Return the next waypoint (x, y) for the policy. Uses _waypoint_search_path when
        waypoint_reward is enabled and a path was built; otherwise returns the target.
        Path index advances in step() via _compute_waypoint_potential(advance=True)."""
        if (
            self._waypoint_search_path is not None
            and len(self._waypoint_search_path) > 0
        ):
            idx = min(self._active_waypoint_idx, len(self._waypoint_search_path) - 1)
            return np.array(self._waypoint_search_path[idx], dtype=np.float64)
        return np.array(self._target, dtype=np.float64)

    def reset(self, seed=None, options=None):
        attempt_seed = seed
        while True:
            try:
                return self._reset_once(attempt_seed, options)
            except RuntimeError:
                if self.procgen_map_maxnum is None or self.procgen_map_maxnum <= 0:
                    raise
                attempt_seed = secrets.randbits(64)

    def _reset_once(self, seed, options):
        super().reset(seed=seed)
        self._np_random = np.random.default_rng(seed)
        self._doors_blocked = set()

        if self.procgen_map_maxnum is not None and self.procgen_map_maxnum > 0:
            min_rooms = self.procgen_map_minnum if self.procgen_map_minnum is not None else 6
            min_rooms = max(1, min(min_rooms, self.procgen_map_maxnum))
            if self.procgen_guarantee_room_count:
                self.rooms, self.doors = _procedural_generate_map_guaranteed(
                    self._np_random, min_rooms, self.procgen_map_maxnum
                )
            else:
                self.rooms, self.doors = _procedural_generate_map(
                    self._np_random, min_rooms, self.procgen_map_maxnum
                )
            self.walls, self.door_connections = _compute_walls_and_door_connections(
                self.rooms, self.doors
            )
            all_lo = np.min([r[0] for r in self.rooms], axis=0)
            all_hi = np.max([r[1] for r in self.rooms], axis=0)
            self.low_bound = np.array(all_lo, dtype=np.float64)
            self.high_bound = np.array(all_hi, dtype=np.float64)
            # Invalidate cached surfaces (geometry changed)
            self._screen_ego = None
            self._screen_full = None
            self._clear_render_caches()

        # Spawn robot: random room (procgen) or (15,15) for default rooms
        if self.procgen_map_maxnum is not None and self.procgen_map_maxnum > 0:
            spawn = self._sample_valid_position()
        else:
            spawn = np.array([MAP_CENTER, MAP_CENTER], dtype=np.float64)
        if self.is_manipulation:
            for _ in range(200):
                if not self._arm_collides_with_walls(
                    arm_angle=0.0, elbow_angle=0.0, base_pos=spawn
                ):
                    self._state = spawn.copy()
                    break
                spawn = self._sample_valid_position()
            else:
                self._state = spawn.copy()
        else:
            self._state = spawn.copy()

        use_procgen = self.procgen_map_maxnum is not None and self.procgen_map_maxnum > 0
        self._visible_locations = None
        self._visible_location_colors = None
        self._target_color_idx = None
        self._true_visible_target = None
        self._incorrect_visible_penalty_indices = set()

        if self.is_manipulation:
            # Object to pick, target = drop-off (always visible)
            self._object_pos = self._sample_valid_position()
            self._target = self._sample_valid_position()
            for _ in range(50):
                if (np.linalg.norm(self._target - self._state) > 1.0 and
                    np.linalg.norm(self._object_pos - self._state) > 0.5 and
                    np.linalg.norm(self._target - self._object_pos) > 1.0):
                    break
                self._object_pos = self._sample_valid_position()
                self._target = self._sample_valid_position()
            if self.unseen_targ:
                n_possible = int(self._np_random.integers(2, 7))
                possible = (self._sample_possible_locations_distributed(n_possible, max_per_room=3)
                            if use_procgen else self._sample_possible_locations(n_possible))
                obj_idx = int(self._np_random.integers(0, len(possible)))
                self._object_pos = np.array(possible[obj_idx], dtype=np.float64)
                self._possible_locations = possible
                self._prior_particles = self._sample_prior_particles_in_rooms(
                    possible, n_particles=PRIOR_PARTICLE_COUNT, sigma=0.25
                )
                self._prior_draw_sample = self._build_prior_draw_sample(possible)
                self._clear_render_caches()
                n_prior = len(self._prior_particles)
                view_range_sq = self.view_range ** 2
                prior_xy = self._prior_particles[:, :2]
                diff = prior_xy - self._state
                dist_sq = np.sum(diff ** 2, axis=1)
                same_room = np.array([self._in_same_room(p, self._state) for p in prior_xy])
                self._prior_is_visited = [(d < view_range_sq and sr) for d, sr in zip(dist_sq, same_room)]
                self._target_seen_this_episode = False
            else:
                self._possible_locations = None
                self._prior_particles = None
                self._prior_draw_sample = None
                self._prior_is_visited = None
                self._target_seen_this_episode = True  # target (drop-off) visible from start
                self._clear_render_caches()
            self._arm_angle = 0.0
            self._elbow_angle = 0.0
            self._gripper_angle = 0.0
            self._holding = False
            self._holding_obstacle_idx = None
            if self.num_obstacles > 0:
                avoid = [self._state, self._object_pos, self._target]
                n_spawn_avoid = 3
                door_min = self._obstacle_center_min_dist_to_doors()
                self._obstacle_positions = []
                for _ in range(self.num_obstacles):
                    p = self._sample_valid_position_avoiding(
                        avoid,
                        min_dist=self._target_obstacle_clearance_min(),
                        min_door_dist=door_min,
                        obstacle_pair_min_dist=OBSTACLE_SPAWN_MIN_SEPARATION,
                        n_spawn_avoid=n_spawn_avoid,
                    )
                    self._obstacle_positions.append(p.copy())
                    avoid.append(p)
            else:
                self._obstacle_positions = []
        else:
            self._object_pos = None
            # Place immovable obstacles before target / possible locations (target stays clear of obstacles).
            if self.num_obstacles > 0:
                avoid = [self._state]
                n_spawn_avoid = 1
                door_min = self._obstacle_center_min_dist_to_doors()
                self._obstacle_positions = []
                for _ in range(self.num_obstacles):
                    p = self._sample_valid_position_avoiding(
                        avoid,
                        min_dist=self._target_obstacle_clearance_min(),
                        min_door_dist=door_min,
                        obstacle_pair_min_dist=OBSTACLE_SPAWN_MIN_SEPARATION,
                        n_spawn_avoid=n_spawn_avoid,
                    )
                    self._obstacle_positions.append(p.copy())
                    avoid.append(p)
            else:
                self._obstacle_positions = []
            if self.unseen_targ:
                n_possible = int(self._np_random.integers(2, 7))
                possible = (self._sample_possible_locations_distributed(n_possible, max_per_room=3)
                            if use_procgen else self._sample_possible_locations(n_possible))
                possible = [tuple(p) for p in possible if self._far_from_obstacles(p)]
                tries = 0
                while len(possible) < max(2, n_possible) and tries < 200:
                    tries += 1
                    q = self._sample_valid_position()
                    if self._far_from_obstacles(q) and self._far_from_locations(
                        q, possible, POSSIBLE_LOCATION_MIN_SEPARATION
                    ):
                        possible.append(tuple(q))
                if len(possible) < 2:
                    for _ in range(300):
                        q = self._sample_valid_position()
                        if self._far_from_obstacles(q) and self._far_from_locations(
                            q, possible, POSSIBLE_LOCATION_MIN_SEPARATION
                        ):
                            possible.append(tuple(q))
                        if len(possible) >= 2:
                            break
                target_idx = int(self._np_random.integers(0, len(possible)))
                self._target = np.array(possible[target_idx], dtype=np.float64)
                visible_avoid = [self._state] + [np.asarray(p, dtype=np.float64) for p in possible]
                self._visible_locations = self._sample_visible_locations(visible_avoid)
                self._visible_location_colors = self._sample_visible_location_colors()
                self._target_color_idx = int(self._np_random.integers(0, NUM_VISIBLE_COLOR_LOCATIONS))
                self._true_visible_target = self._visible_locations[self._target_color_idx].copy()
                self._possible_locations = possible
                self._prior_particles = self._sample_prior_particles_in_rooms(
                    possible, n_particles=PRIOR_PARTICLE_COUNT, sigma=0.25
                )
                self._prior_draw_sample = self._build_prior_draw_sample(possible)
                self._clear_render_caches()
                n_prior = len(self._prior_particles)
                view_range_sq = self.view_range ** 2
                prior_xy = self._prior_particles[:, :2]
                diff = prior_xy - self._state
                dist_sq = np.sum(diff ** 2, axis=1)
                same_room = np.array([self._in_same_room(p, self._state) for p in prior_xy])
                self._prior_is_visited = [(d < view_range_sq and sr) for d, sr in zip(dist_sq, same_room)]
                self._target_seen_this_episode = False
            else:
                self._target = self._sample_valid_position()
                for _ in range(200):
                    if (
                        np.linalg.norm(self._target - self._state) > 1.0
                        and self._far_from_obstacles(self._target)
                    ):
                        break
                    self._target = self._sample_valid_position()
                self._possible_locations = None
                self._prior_particles = None
                self._prior_draw_sample = None
                self._prior_is_visited = None
                self._target_seen_this_episode = True  # target known from start
                self._clear_render_caches()

        self._step_count = 0
        self._ever_succeeded = False
        self._success_bonus_given = False
        self._step_at_success = None
        self._wall_hit_before_target_seen = False
        self._ever_hit_wall = False
        self._wall_change_since_cond_dict = False
        self._episode_start_state = self._state.copy()
        self._prev_state = self._state.copy()
        if self.is_manipulation:
            self._curr_dist_to_target = float(np.linalg.norm(self._target - self._object_pos))
        else:
            self._curr_dist_to_target = float(np.linalg.norm(self._target - self._state))
            self._cached_heuristic_dist = self._heuristic_dist_to_target(
                self._state,
                self._nav_distance_reward_target(),
            )
        self._min_dist_to_target = self._curr_dist_to_target

        if not self.is_manipulation:
            self._build_waypoint_search_path()

        obs = self._get_observation()
        return obs.astype(np.float32), {}

    def _proportion_prior_particles_visited(self):
        """Fraction of prior belief particles the agent has visited (seen) this episode."""
        if self._prior_is_visited is None or len(self._prior_is_visited) == 0:
            return 0.0
        return float(sum(1 for v in self._prior_is_visited if v)) / len(
            self._prior_is_visited
        )

    def get_step_metrics(self):
        """Step metrics for rppo_baseline tensorboard logging."""
        return {"dist_to_target": self._curr_dist_to_target}

    def get_episode_metrics(self):
        """Episode metrics for rppo_baseline tensorboard logging."""
        return {
            "success": 1.0 if self._last_episode_success else 0.0,
            "final_dist_to_target": self._last_episode_final_dist,
            "steps_to_optimal_diff": self._last_episode_steps_to_optimal_diff,
            "proportion_is_seen": float(self._last_episode_proportion_is_seen),
        }

    def step(self, action):
        # Distance before step (for reward = prev_dist - curr_dist)
        if self.is_manipulation:
            prev_dist = np.linalg.norm(self._target - self._object_pos)
        else:
            prev_dist = self._cached_heuristic_dist
        prev_waypoint_potential = None
        if (
            not self.no_search_reward
            and self.waypoint_reward
            and not self.is_manipulation
            and self._waypoint_search_path is not None
        ):
            prev_waypoint_potential = self._compute_waypoint_potential(self._state.copy(), advance=False)

        self._prev_state = self._state.copy()
        action = np.asarray(action, dtype=np.float64)
        color_goal_task = False
        visible_commit = False
        commit_trigger = False
        if self.is_manipulation:
            action = np.clip(action, [-1, -1, -1, -1, -1, 0], [1, 1, 1, 1, 1, 1])
            dx, dy = action[:2] * self.action_scale * self.movement_step_size
            d_arm, d_elbow, d_gripper = action[2:5] * 0.15
            suction = action[5]  # 1 = suction on (hold to carry), 0 = release
        else:
            flat = action.flatten()
            if flat.shape[0] >= 3:
                commit_raw = float(np.clip(flat[2], 0.0, 1.0))
            else:
                commit_raw = 0.0
            commit_trigger = commit_raw > VISIBLE_GOAL_COMMIT_THRESHOLD
            motor = np.clip(flat[:2], -1.0, 1.0)
            dx, dy = motor * self.action_scale * self.movement_step_size

        new_pos = self._state + np.array([dx, dy])

        # Clamp to world bounds
        new_pos = np.clip(new_pos, self.low_bound, self.high_bound)

        wall_penalty_this_step = 0.0
        hit_wall_movement = self._wall_collides(self._state, new_pos)
        arm_hit_wall = False
        # Wall collision (physics + episode flags); proximity warning reward is applied after state update.
        if hit_wall_movement:
            if self.wall_avoid:
                self._ever_hit_wall = True
                self._wall_change_since_cond_dict = True
                if not self._target_seen_this_episode:
                    self._wall_hit_before_target_seen = True
            new_pos = self._state.copy()

        # Must be inside a room
        if not self._point_in_some_room(new_pos):
            new_pos = self._state.copy()

        # Object collision when not holding (robot cannot push object)
        if self.is_manipulation and not self._holding:
            obj_dist = _point_to_segment_dist(
                self._object_pos, self._state, new_pos
            )
            if obj_dist < self.robot_radius + self.object_radius:
                new_pos = self._state.copy()

        # Obstacle collision: robot cannot move through obstacles (unless holding one in manipulation)
        if self._obstacle_positions:
            for i, obs_pos in enumerate(self._obstacle_positions):
                if self.is_manipulation and self._holding_obstacle_idx == i:
                    continue
                obs_dist = _point_to_segment_dist(obs_pos, self._state, new_pos)
                if obs_dist < self.robot_radius + self.obstacle_radius:
                    new_pos = self._state.copy()
                    break

        if self.is_manipulation:
            new_arm = (self._arm_angle + d_arm) % (2 * np.pi)
            new_elbow = np.clip(self._elbow_angle + d_elbow, -np.pi * 0.8, np.pi * 0.8)
            arm_collides = self._arm_collides_with_walls(
                arm_angle=new_arm, elbow_angle=new_elbow, base_pos=new_pos
            )
            if arm_collides:
                arm_hit_wall = True
                if self.wall_avoid:
                    self._ever_hit_wall = True
                    self._wall_change_since_cond_dict = True
                    if not self._target_seen_this_episode:
                        self._wall_hit_before_target_seen = True
                # No movement at all when arm would collide with wall
                pass
            else:
                self._state = new_pos
                self._arm_angle = new_arm
                self._elbow_angle = new_elbow
                self._gripper_angle = (self._gripper_angle + d_gripper) % (2 * np.pi)
        else:
            self._state = new_pos

        # Wall avoidance: proximity warning (per-step) plus fixed penalty on actual wall contact.
        if self.wall_avoid and self._min_dist_point_to_walls(self._state) <= self.wall_warn_distance:
            wall_penalty_this_step += -5.0 / self.max_steps
        if hit_wall_movement or arm_hit_wall:
            wall_penalty_this_step += -5.0

        if self.is_manipulation:
            gripper_pos = self._compute_gripper_pos()
            grab_dist_obj = self.object_radius + 0.08
            grab_dist_obs = self.obstacle_radius + 0.08

            if suction > 0.5:
                if not self._holding:
                    if np.linalg.norm(gripper_pos - self._object_pos) < grab_dist_obj:
                        self._holding = True
                        self._holding_obstacle_idx = None
                    elif self._obstacle_positions:
                        for i, obs_pos in enumerate(self._obstacle_positions):
                            if np.linalg.norm(gripper_pos - obs_pos) < grab_dist_obs:
                                self._holding = True
                                self._holding_obstacle_idx = i
                                break
            else:
                if self._holding:
                    if self._holding_obstacle_idx is not None:
                        self._obstacle_positions[self._holding_obstacle_idx] = gripper_pos.copy()
                    else:
                        self._object_pos = gripper_pos.copy()
                    self._holding = False
                    self._holding_obstacle_idx = None

            if self._holding:
                if self._holding_obstacle_idx is not None:
                    self._obstacle_positions[self._holding_obstacle_idx] = gripper_pos.copy()
                else:
                    self._object_pos = gripper_pos.copy()

            # Success: object at drop-off target (robot need not be at target)
            curr_dist = np.linalg.norm(self._object_pos - self._target)
            at_target = curr_dist < self.success_threshold
            success = at_target
            if self.wall_avoid:
                success = success and not self._ever_hit_wall
            reward = prev_dist - curr_dist + wall_penalty_this_step
            if success and not self._success_bonus_given:
                reward += SUCCESS_BONUS
                self._success_bonus_given = True
                self._step_at_success = self._step_count + 1
            if not success:
                reward -= 2.0 / self.max_steps
        else:
            reward = wall_penalty_this_step
            # Prior particle visibility: update is_visited, set _target_seen_this_episode before reward
            # Target and particles only visible when in same room (walls block vision)
            if self.unseen_targ and (self._prior_particles is None or self._prior_is_visited is None):
                if self._point_in_view_from(self._target, self._state):
                    self._target_seen_this_episode = True
            if self.unseen_targ and self._prior_particles is not None and self._prior_is_visited is not None:
                view_range_sq = self.view_range ** 2
                unseen_idx = [i for i in range(len(self._prior_is_visited)) if not self._prior_is_visited[i]]
                for i in unseen_idx:
                    p_xy = self._prior_particles[i, :2]
                    if self._in_same_room(p_xy, self._state):
                        d = p_xy - self._state
                        if d[0] * d[0] + d[1] * d[1] < view_range_sq:
                            self._prior_is_visited[i] = True
                            if not self.no_search_reward:
                                reward += 5 / len(self._prior_particles)
                targ_in_view = self._point_in_view_from(self._target, self._state)
                if targ_in_view and not self._target_seen_this_episode:
                    self._target_seen_this_episode = True
                    num_unseen = sum(1 for v in self._prior_is_visited if not v)
                    if not self.no_search_reward:
                        reward += 5 / len(self._prior_particles) * num_unseen
                    for i in range(len(self._prior_is_visited)):
                        self._prior_is_visited[i] = True

            reward_target = self._nav_distance_reward_target()
            curr_dist_heuristic = self._heuristic_dist_to_target(self._state, reward_target)
            self._cached_heuristic_dist = curr_dist_heuristic
            curr_dist = np.linalg.norm(np.asarray(reward_target, dtype=np.float64) - self._state)

            visible_hit_idx, visible_hit_dist = self._visible_location_hit()
            color_goal_task = self._color_goal_task_enabled()
            at_visible_location = (
                color_goal_task
                and visible_hit_dist <= VISIBLE_LOCATION_TERMINATION_RADIUS
            )
            if color_goal_task:
                visible_commit = at_visible_location and commit_trigger
                at_target = (
                    visible_commit
                    and visible_hit_idx == self._target_color_idx
                )
                success = (
                    visible_commit
                    and visible_hit_idx == self._target_color_idx
                )
                if visible_commit and visible_hit_idx != self._target_color_idx:
                    reward += VISIBLE_LOCATION_INCORRECT_TARGET_PENALTY
            else:
                at_target = curr_dist < self.success_threshold
                success = at_target
            if self.wall_avoid:
                success = success and not self._ever_hit_wall

            # Distance reward: waypoint progression potential or heuristic distance to target
            if (
                prev_waypoint_potential is not None
                and not (color_goal_task and self._target_seen_this_episode)
            ):
                curr_waypoint_potential = self._compute_waypoint_potential(self._state, advance=True)
                reward += prev_waypoint_potential - curr_waypoint_potential
            else:
                if color_goal_task and self._target_seen_this_episode:
                    prev_dist_for_reward = self._heuristic_dist_to_target(self._prev_state, reward_target)
                else:
                    prev_dist_for_reward = prev_dist
                reward += prev_dist_for_reward - curr_dist_heuristic
            if success and not self._success_bonus_given:
                reward += SUCCESS_BONUS
                self._success_bonus_given = True
                self._step_at_success = self._step_count + 1
            if not success:
                reward -= 2.0 / self.max_steps

        self._step_count += 1
        if success:
            self._ever_succeeded = True
        if self.is_manipulation:
            goal_done = at_target
        else:
            goal_done = visible_commit if color_goal_task else at_target
        # End episode when the goal is reached even if wall_avoid disallows counting as success.
        terminated = (goal_done or (self._step_count >= self.max_steps)) or (
            self._ever_hit_wall and self.wall_avoid
        )
        truncated = False
        if terminated:
            self._last_episode_success = self._ever_succeeded
            self._last_episode_final_dist = float(curr_dist)
            self._last_episode_proportion_is_seen = self._proportion_prior_particles_visited()
            # Steps to success (or max_steps if not succeeded) minus optimal steps (waypoint path if built, else heuristic)
            steps_to_success = (
                self._step_at_success if self._ever_succeeded else self.max_steps
            )
            if self._episode_start_state is not None:
                if (
                    self.waypoint_reward
                    and not self.no_search_reward
                    and self._waypoint_search_path is not None
                    and len(self._waypoint_search_path) > 0
                    and self._waypoint_path_tail is not None
                ):
                    path_length = float(
                        np.linalg.norm(
                            self._episode_start_state - self._waypoint_search_path[0]
                        )
                        + self._waypoint_path_tail[0]
                    )
                else:
                    path_length = self._heuristic_dist_to_target(
                        self._episode_start_state, self._target
                    )
                optimal_steps = path_length / 0.3
                self._last_episode_steps_to_optimal_diff = (
                    float(steps_to_success) - optimal_steps
                )

        self._curr_dist_to_target = float(curr_dist)
        if curr_dist < self._min_dist_to_target:
            self._min_dist_to_target = float(curr_dist)

        obs = self._get_observation()
        info = {"is_success": self._ever_succeeded, "distance": float(curr_dist)}

        return obs.astype(np.float32), float(reward), terminated, truncated, info

    def get_state(self):
        """Return full state for planning/rollout. Includes pose, map (rooms, doors), prior particles and is_visited.
        Layout: [robot(2), object?(2), target(2), n_rooms, n_doors, rooms_flat..., doors_flat...,
                 n_prior?, prior_flat?, prior_is_visited?, n_possible?, possible_flat?,
                 n_obs?, obs_flat? (nav immovable obstacles when num_obstacles > 0)]
        Manipulation: robot, object, target. Nav: robot, target. Map appended for reset_to_state."""
        if self.is_manipulation:
            pose = np.concatenate([self._state, self._object_pos, self._target])
        else:
            planner_visible_target = (
                self._true_visible_target
                if self._true_visible_target is not None
                else self._target
            )
            pose = np.concatenate([self._state, self._target, planner_visible_target])
        n_rooms = len(self.rooms)
        n_doors = len(self.doors)
        rooms_flat = np.array(
            [[r[0][0], r[0][1], r[1][0], r[1][1]] for r in self.rooms],
            dtype=np.float64,
        ).flatten()
        doors_flat = np.array(
            [[d[0][0], d[0][1], d[1][0], d[1][1]] for d in self.doors],
            dtype=np.float64,
        ).flatten()
        map_part = np.concatenate(
            [[float(n_rooms), float(n_doors)], rooms_flat, doors_flat]
        )
        out = [pose, map_part]
        if self._prior_particles is not None and self._prior_is_visited is not None:
            n_prior = len(self._prior_particles)
            prior_flat = self._prior_particles.flatten()
            is_visited_flat = np.array([1.0 if v else 0.0 for v in self._prior_is_visited], dtype=np.float64)
            out.append(np.concatenate([[float(n_prior)], prior_flat, is_visited_flat]))
        if self._possible_locations is not None:
            n_possible = len(self._possible_locations)
            possible_flat = np.array(self._possible_locations, dtype=np.float64).flatten()
            out.append(np.concatenate([[float(n_possible)], possible_flat]))
        if self._visible_locations is not None and self._target_color_idx is not None:
            n_visible = len(self._visible_locations)
            visible_flat = np.array(self._visible_locations, dtype=np.float64).flatten()
            out.append(
                np.concatenate(
                    [
                        [float(n_visible)],
                        visible_flat,
                        [float(self._target_color_idx)],
                    ]
                )
            )
        if not self.is_manipulation and self.num_obstacles > 0 and self._obstacle_positions:
            n_obs = len(self._obstacle_positions)
            obs_flat = np.concatenate([p.reshape(2) for p in self._obstacle_positions])
            out.append(np.concatenate([[float(n_obs)], obs_flat]))
        return np.concatenate(out).astype(np.float64)

    def is_success(self):
        """Return True if the task has been achieved at any point this episode."""
        return bool(self._ever_succeeded)

    def compute_stats_dict(self):
        """Return statistics for rollout logging (hl_repredict API).
        Computes episode metrics at call time from current state (before reset)."""
        # Final distance: current distance to target
        if self.is_manipulation:
            final_dist = float(np.linalg.norm(self._target - self._object_pos))
        else:
            final_dist = float(np.linalg.norm(self._target - self._state))
        success = 1.0 if self._ever_succeeded else 0.0

        # steps_to_optimal_diff: steps taken to success (or max_steps) minus optimal path steps
        steps_to_optimal_diff = 0.0
        if self._episode_start_state is not None:
            steps_to_success = (
                self._step_at_success
                if (self._ever_succeeded and self._step_at_success is not None)
                else self._step_count
            )
            if (
                self.waypoint_reward
                and not self.no_search_reward
                and self._waypoint_search_path is not None
                and len(self._waypoint_search_path) > 0
                and self._waypoint_path_tail is not None
            ):
                path_length = float(
                    np.linalg.norm(
                        self._episode_start_state - self._waypoint_search_path[0]
                    )
                    + self._waypoint_path_tail[0]
                )
            else:
                path_length = self._heuristic_dist_to_target(
                    self._episode_start_state, self._target
                )
            optimal_steps = path_length / self.movement_step_size
            steps_to_optimal_diff = float(steps_to_success) - optimal_steps

        return {
            "dist_to_targ": float(self._curr_dist_to_target),
            "min_dist": float(self._min_dist_to_target) if self._min_dist_to_target < float("inf") else float(self._curr_dist_to_target),
            "success": success,
            "final_dist_to_target": final_dist,
            "steps_to_optimal_diff": steps_to_optimal_diff,
            "proportion_is_seen": self._proportion_prior_particles_visited(),
        }

    def reset_wall_change_since_task_change(self):
        """Clear segment-local wall flag for get_cond_dict pre/post (also invoked at end of get_cond_dict)."""
        self._wall_change_since_cond_dict = False

    def _door_wall_for_room_nav(self, door, room):
        """
        Which wall of `room` the door lies on. Matches nav_2d_belief rollout_logic:
        1=top (y=ry_hi), 2=right (x=rx_hi), 3=bottom (y=ry_lo), 4=left (x=rx_lo).
        """
        (rx_lo, ry_lo), (rx_hi, ry_hi) = room
        (d0, d1) = door
        cx = (d0[0] + d1[0]) / 2.0
        cy = (d0[1] + d1[1]) / 2.0
        tol = 1e-2
        if abs(cy - ry_hi) < tol:
            return 1
        if abs(cx - rx_hi) < tol:
            return 2
        if abs(cy - ry_lo) < tol:
            return 3
        if abs(cx - rx_lo) < tol:
            return 4
        return 0

    def _task_object_to_optional_wall_idx(self, task_object):
        """
        HL task-object selection -> door wall index 1..4 if specified (nav_2d_belief encoding),
        or None if not a cardinal (e.g. 2-class action-only encoding, or index 0).
        """
        if task_object is None:
            return None
        try:
            if isinstance(task_object, (list, tuple)) and len(task_object) > 0:
                v = int(task_object[0])
            else:
                arr = np.asarray(task_object, dtype=np.float64).flatten()
                if arr.size > 1:
                    v = int(np.argmax(arr))
                elif arr.size == 1:
                    v = int(float(arr[0]))
                else:
                    return None
        except Exception:
            return None
        if 1 <= v <= 4:
            return v
        return None

    def _has_any_exit_to_other_room(self):
        """True if current room has a door connecting to a different room."""
        if not getattr(self, "rooms", None) or not getattr(self, "doors", None) or not getattr(self, "door_connections", None):
            return True
        pos = np.asarray(self._state[:2], dtype=np.float64)
        ri = None
        for i, room in enumerate(self.rooms):
            if _rect_contains_point(room, pos):
                ri = i
                break
        if ri is None:
            return False
        for di, _door in enumerate(self.doors):
            if di >= len(self.door_connections):
                continue
            r0, r1 = self.door_connections[di]
            if r0 != ri and r1 != ri:
                continue
            if r0 != r1:
                return True
        return False

    def _has_exit_to_other_room_on_wall(self, wall_idx):
        """True if a door on wall `wall_idx` (1–4) of the current room connects to another room."""
        if wall_idx < 1 or wall_idx > 4:
            return self._has_any_exit_to_other_room()
        if not getattr(self, "rooms", None) or not getattr(self, "doors", None) or not getattr(self, "door_connections", None):
            return True
        pos = np.asarray(self._state[:2], dtype=np.float64)
        ri = None
        for i, room in enumerate(self.rooms):
            if _rect_contains_point(room, pos):
                ri = i
                break
        if ri is None:
            return False
        room = self.rooms[ri]
        for di, door in enumerate(self.doors):
            if di >= len(self.door_connections):
                continue
            r0, r1 = self.door_connections[di]
            if r0 != ri and r1 != ri:
                continue
            if r0 == r1:
                continue
            if self._door_wall_for_room_nav(door, room) == wall_idx:
                return True
        return False

    def _pre_navigate_to_other_room(self, hl_param, task_object=None):
        """Require an adjacent room reachable via a door; optionally on the proposed wall (1–4)."""
        w = self._task_object_to_optional_wall_idx(task_object)
        if w is None:
            return self._has_any_exit_to_other_room()
        return self._has_exit_to_other_room_on_wall(w)

    def get_cond_dict(self):
        """Return pre/post conditions for action switching (hl_repredict API).
        Supports nav_2d and nav_2d_belief action names.

        pre(hl_param, task_object=None) and post(..., task_object=None) receive the HL task-object
        selection (index list or one-hot) for the action being checked."""
        thresh = self.success_threshold

        def _at_target():
            if self.is_manipulation:
                return float(np.linalg.norm(self._target - self._object_pos)) < thresh
            if self._color_goal_task_enabled() and self._target_seen_this_episode:
                return float(np.linalg.norm(self._true_visible_target - self._state)) < thresh
            return float(np.linalg.norm(self._target - self._state)) < thresh

        def _in_other_room(prev_state):
            if prev_state is None or len(prev_state) < 2:
                return False
            prev_pos = np.asarray(prev_state[:2], dtype=np.float64)
            return not self._in_same_room(self._state, prev_pos)

        def _displacement_matches_proposed(proposed_hl_param, prev_state, hl_param):
            """Post: actual relative distance traveled matches what the network proposed."""
            if prev_state is None or len(prev_state) < 2:
                return False
            if proposed_hl_param is None:
                return False
            prev_pos = np.asarray(prev_state[:2], dtype=np.float64)
            curr_pos = np.asarray(self._state[:2], dtype=np.float64)
            actual_displacement = curr_pos - prev_pos
            proposed = np.asarray(proposed_hl_param, dtype=np.float64).flatten()[:2]
            return float(np.linalg.norm(actual_displacement - proposed)) < thresh

        def _no_wall_collision():
            """When wall_avoid: pre/post require no wall collision since last HL task change."""
            return not self.wall_avoid or not self._wall_change_since_cond_dict

        cond = {
            "navigate_to_other_room": {
                "pre": lambda hl_param, task_object=None: self._pre_navigate_to_other_room(hl_param, task_object),
                "post": lambda prev_hl_param, prev_state, hl_param, task_object=None: _no_wall_collision()
                and _in_other_room(prev_state)
            },
            "nav_to_targ_and_observe": {
                "pre": lambda hl_param, task_object=None: not self._target_seen_this_episode,
                "post": lambda prev_hl_param, prev_state, hl_param, task_object=None: _no_wall_collision() and _displacement_matches_proposed(prev_hl_param, prev_state, hl_param),
            },
            "nav_to_certain_targ": {
                "pre": lambda hl_param, task_object=None: self._target_seen_this_episode
                and self._in_same_room(
                    self._state,
                    self._true_visible_target if self._color_goal_task_enabled() else self._target,
                ),
                "post": lambda prev_hl_param, prev_state, hl_param, task_object=None: _no_wall_collision() and _at_target(),
            },
        }
        self.reset_wall_change_since_task_change()
        return cond

    @staticmethod
    def _nav_state_has_visible_target_pose(state):
        """Detect nav state layout [robot, hidden_target, visible_target, map...]."""
        state = np.asarray(state, dtype=np.float64)
        if len(state) < 8:
            return False
        n_rooms = state[6]
        n_doors = state[7]
        if abs(n_rooms - round(n_rooms)) > 1e-6 or abs(n_doors - round(n_doors)) > 1e-6:
            return False
        n_rooms = int(round(n_rooms))
        n_doors = int(round(n_doors))
        if n_rooms <= 0 or n_rooms > 50 or n_doors < 0 or n_doors > 100:
            return False
        return len(state) >= 8 + n_rooms * 4 + n_doors * 4

    def reset_to_state(self, state):
        """Reset to a specific state. If state includes map (rooms, doors), restores map too.
        Accepts short state [robot, object?, target] or full state with map appended."""
        state = np.asarray(state, dtype=np.float64)
        if self.is_manipulation:
            pose_len = 6
        else:
            pose_len = 6 if self._nav_state_has_visible_target_pose(state) else 4
        pose = state[:pose_len]
        self._state = pose[:2].copy()
        if self.is_manipulation:
            self._object_pos = pose[2:4].copy()
            self._target = pose[4:6].copy()
        else:
            self._target = pose[2:4].copy()
            if pose_len >= 6:
                self._true_visible_target = pose[4:6].copy()
        self._prev_state = self._state.copy()
        self._step_count = 0
        self._ever_succeeded = False
        self._success_bonus_given = False
        self._wall_hit_before_target_seen = False
        self._ever_hit_wall = False
        self._wall_change_since_cond_dict = False
        self._episode_start_state = self._state.copy()
        if self.is_manipulation:
            self._curr_dist_to_target = float(np.linalg.norm(self._target - self._object_pos))
        else:
            self._curr_dist_to_target = float(np.linalg.norm(self._target - self._state))
            self._cached_heuristic_dist = self._heuristic_dist_to_target(self._state, self._target)
        self._min_dist_to_target = self._curr_dist_to_target
        if self.is_manipulation:
            self._arm_angle = 0.0
            self._elbow_angle = 0.0
            self._gripper_angle = 0.0
            self._holding = False
            self._holding_obstacle_idx = None
            self._obstacle_positions = []
        self._possible_locations = None
        self._visible_locations = None
        self._visible_location_colors = None
        self._target_color_idx = None
        self._incorrect_visible_penalty_indices = set()
        if pose_len < 6:
            self._true_visible_target = None

        map_end = pose_len
        if len(state) >= pose_len + 2:
            n_rooms = int(state[pose_len])
            n_doors = int(state[pose_len + 1])
            map_end = pose_len + 2 + n_rooms * 4 + n_doors * 4
            expected_len = map_end
            if n_rooms > 0 and n_doors >= 0 and len(state) >= expected_len:
                rooms_flat = state[pose_len + 2 : pose_len + 2 + n_rooms * 4]
                doors_flat = state[
                    pose_len + 2 + n_rooms * 4 : pose_len + 2 + n_rooms * 4 + n_doors * 4
                ]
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
                self.rooms = [tuple(r) for r in rooms]
                self.doors = [tuple(d) for d in doors]
                self.walls, self.door_connections = _compute_walls_and_door_connections(
                    self.rooms, self.doors
                )
                all_lo = np.min([r[0] for r in self.rooms], axis=0)
                all_hi = np.max([r[1] for r in self.rooms], axis=0)
                self.low_bound = np.array(all_lo, dtype=np.float64)
                self.high_bound = np.array(all_hi, dtype=np.float64)
                self._screen_ego = None
                self._screen_full = None
                self._clear_render_caches()

            # Prior particles and is_visited (unseen_targ mode; from get_state).
            # New episodes store x,y,color_idx; accept older x,y states as well.
            prior_end = map_end
            if self.unseen_targ and len(state) >= map_end + 1:
                n_prior = int(state[map_end])
                for particle_dim in (3, 2):
                    prior_len = 1 + n_prior * particle_dim + n_prior
                    if n_prior <= 0 or len(state) < map_end + prior_len:
                        continue
                    candidate_end = map_end + prior_len
                    plausible_suffix = True
                    if len(state) >= candidate_end + 1:
                        n_possible_candidate = int(state[candidate_end])
                        possible_len = 1 + n_possible_candidate * 2
                        plausible_suffix = (
                            n_possible_candidate >= 0
                            and len(state) >= candidate_end + possible_len
                        )
                    if not plausible_suffix:
                        continue
                    prior_flat = state[
                        map_end + 1 : map_end + 1 + n_prior * particle_dim
                    ]
                    is_visited_flat = state[
                        map_end + 1 + n_prior * particle_dim : map_end + prior_len
                    ]
                    if not np.all(
                        (is_visited_flat >= -1e-6) & (is_visited_flat <= 1.0 + 1e-6)
                    ):
                        continue
                    self._prior_particles = prior_flat.reshape(n_prior, particle_dim).copy()
                    if particle_dim == 2:
                        if self._np_random is None:
                            self._np_random = np.random.default_rng()
                        colors = self._np_random.integers(
                            0, NUM_VISIBLE_COLOR_LOCATIONS, size=(n_prior, 1)
                        )
                        self._prior_particles = np.concatenate(
                            [self._prior_particles, colors.astype(np.float64)], axis=1
                        )
                    self._prior_is_visited = [bool(v > 0.5) for v in is_visited_flat]
                    self._target_seen_this_episode = all(self._prior_is_visited)
                    self._clear_render_caches()
                    prior_end = candidate_end
                    break
            # Possible locations (when target unseen; from get_state)
            if (not self.is_manipulation) and self.unseen_targ and len(state) >= prior_end + 1:
                n_possible = int(state[prior_end])
                possible_len = 1 + n_possible * 2
                if n_possible > 0 and len(state) >= prior_end + possible_len:
                    possible_flat = state[prior_end + 1 : prior_end + possible_len]
                    self._possible_locations = [
                        tuple(possible_flat[i * 2 : (i + 1) * 2]) for i in range(n_possible)
                    ]
                    prior_end = prior_end + possible_len
            # Visible colored locations: [n_visible, xy..., target_color_idx].
            if self.unseen_targ and len(state) >= prior_end + 1:
                n_visible = int(state[prior_end])
                visible_len = 1 + n_visible * 2 + 1
                if n_visible > 0 and len(state) >= prior_end + visible_len:
                    visible_flat = state[prior_end + 1 : prior_end + 1 + n_visible * 2]
                    self._visible_locations = [
                        np.array(
                            [visible_flat[i * 2], visible_flat[i * 2 + 1]],
                            dtype=np.float64,
                        )
                        for i in range(n_visible)
                    ]
                    self._target_color_idx = int(state[prior_end + 1 + n_visible * 2])
                    if 0 <= self._target_color_idx < len(self._visible_locations):
                        self._true_visible_target = self._visible_locations[self._target_color_idx].copy()
                    if self._np_random is None:
                        self._np_random = np.random.default_rng()
                    self._visible_location_colors = self._sample_visible_location_colors()
                    prior_end = prior_end + visible_len
            # Obstacles (manipulation only, after map; when prior not present)
            elif self.is_manipulation and len(state) >= map_end + 1:
                n_obs = int(state[map_end])
                if n_obs > 0 and len(state) >= map_end + 1 + n_obs * 2:
                    obs_flat = state[map_end + 1 : map_end + 1 + n_obs * 2]
                    self._obstacle_positions = [
                        np.array([obs_flat[i * 2], obs_flat[i * 2 + 1]], dtype=np.float64)
                        for i in range(n_obs)
                    ]
            if not self.is_manipulation:
                self._obstacle_positions = Nav2DRoomsEnv.nav_obstacle_positions_from_state_vector(
                    state, self.unseen_targ
                )
            # Match reset(): draw prior blotches from possible_locations when present, else 50 farthest particles
            if self.unseen_targ and self._prior_particles is not None and len(self._prior_particles) > 0:
                if self._possible_locations:
                    self._prior_draw_sample = self._build_prior_draw_sample(self._possible_locations)
                else:
                    self._prior_draw_sample = self._build_prior_draw_sample_from_particles()

        if not self.is_manipulation:
            self._cached_heuristic_dist = self._heuristic_dist_to_target(
                self._state, self._target
            )
            self._build_waypoint_search_path()

        obs = self._get_observation()
        return obs.astype(np.float32), {}

    @staticmethod
    def nav_obstacle_positions_from_state_vector(state, unseen_targ):
        """Parse immovable nav obstacle positions from suffix of get_state (after map / optional belief)."""
        state = np.asarray(state, dtype=np.float64)
        pose_len = 6 if Nav2DRoomsEnv._nav_state_has_visible_target_pose(state) else 4
        if len(state) < pose_len + 2:
            return []
        n_rooms = int(state[pose_len])
        n_doors = int(state[pose_len + 1])
        map_end = pose_len + 2 + n_rooms * 4 + n_doors * 4
        if len(state) < map_end:
            return []
        layout_end = map_end
        if unseen_targ:
            if len(state) >= map_end + 1:
                n_prior = int(state[map_end])
                for particle_dim in (3, 2):
                    prior_len = 1 + n_prior * particle_dim + n_prior
                    if len(state) >= map_end + prior_len:
                        is_visited_start = map_end + 1 + n_prior * particle_dim
                        is_visited_flat = state[is_visited_start : map_end + prior_len]
                        if not np.all(
                            (is_visited_flat >= -1e-6)
                            & (is_visited_flat <= 1.0 + 1e-6)
                        ):
                            continue
                        layout_end = map_end + prior_len
                        break
            if len(state) >= layout_end + 1:
                n_possible = int(state[layout_end])
                possible_len = 1 + n_possible * 2
                if len(state) >= layout_end + possible_len:
                    layout_end = layout_end + possible_len
            if len(state) >= layout_end + 1:
                n_visible = int(state[layout_end])
                visible_len = 1 + n_visible * 2 + 1
                if n_visible > 0 and len(state) >= layout_end + visible_len:
                    color_idx = int(state[layout_end + 1 + n_visible * 2])
                    if 0 <= color_idx < n_visible:
                        layout_end = layout_end + visible_len
        if len(state) <= layout_end:
            return []
        n_obs = int(state[layout_end])
        need = layout_end + 1 + 2 * n_obs
        if n_obs <= 0 or len(state) < need:
            return []
        obs_flat = state[layout_end + 1 : need]
        return [
            np.array([obs_flat[i * 2], obs_flat[i * 2 + 1]], dtype=np.float64)
            for i in range(n_obs)
        ]

    def get_possible_locations(self):
        """When unseen_targ, return list of (x,y) possible target locations."""
        return list(self._possible_locations) if self._possible_locations else []

    def _get_observation(self):
        """Two-image obs for PPO baseline: [full_map, egocentric] in CHW format, flattened.
        Matches FloorplanEnvTworoom / PairImageFusionCNNFeatureExtractor convention.
        Renders directly at obs_size (no downsampling)."""
        ego = self._render_egocentric(self.obs_size)
        full = self._render_full_map(self.obs_size)
        ego_obs = ego.astype(np.float32)
        full_obs = full.astype(np.float32)
        # Transpose HWC -> CHW, then flatten; order [full, ego] per floorplan_env_tworoom
        full_chw = full_obs.transpose(2, 0, 1).flatten()
        ego_chw = ego_obs.transpose(2, 0, 1).flatten()
        return np.concatenate([full_chw, ego_chw])

    def _get_current_room_for_ego_map(self):
        """Return the room the agent is in for ego map view. Room-centric: view changes only when room changes.
        Fallback: if agent is in doorway (no room), use nearest room by distance to center."""
        room = self._room_containing_point(self._state)
        if room is not None:
            return room
        # Agent in doorway or boundary - use nearest room
        (x_lo, y_lo), (x_hi, y_hi) = self.rooms[0]
        best = (self.rooms[0], np.inf)
        for r in self.rooms:
            (xl, yl), (xh, yh) = r
            cx, cy = (xl + xh) / 2, (yl + yh) / 2
            d = np.linalg.norm(self._state - np.array([cx, cy]))
            if d < best[1]:
                best = (r, d)
        return best[0]

    def _get_current_room_index_for_ego_map(self):
        """Return room index for ego map cache key. Uses same fallback as _get_current_room_for_ego_map."""
        room = self._get_current_room_for_ego_map()
        for ri, r in enumerate(self.rooms):
            if r == room:
                return ri
        return 0

    def _world_to_ego_map_pixel_for_room(self, pos, room, size=None):
        """Map world pos to pixel in room-centered ego map view for a given room."""
        sx = size if size is not None else self.img_size
        cache_key = (sx, room)
        proj = self._ego_projection_cache.get(cache_key)
        if proj is None:
            (x_lo, y_lo), (x_hi, y_hi) = room
            view_low_x = ((x_lo + x_hi) / 2) - (EGO_MAP_EXTENT / 2)
            view_low_y = ((y_lo + y_hi) / 2) - (EGO_MAP_EXTENT / 2)
            world_w = EGO_MAP_EXTENT
            world_h = EGO_MAP_EXTENT
            scale = (sx - 2) / max(world_w, world_h)
            scaled_w = world_w * scale
            scaled_h = world_h * scale
            pad_x = max(0.0, (sx - 2 - scaled_w) / 2)
            pad_y = max(0.0, (sx - 2 - scaled_h) / 2)
            proj = (view_low_x, view_low_y, scale, pad_x, pad_y, scaled_h, world_h)
            self._ego_projection_cache[cache_key] = proj
        view_low_x, view_low_y, scale, pad_x, pad_y, scaled_h, world_h = proj
        px = int((pos[0] - view_low_x) * scale + 1 + pad_x)
        norm_y = (pos[1] - view_low_y) / world_h
        py = int(1 + pad_y + (1 - norm_y) * scaled_h)
        return (np.clip(px, 0, sx - 1), np.clip(py, 0, sx - 1))

    def _world_to_ego_map_pixel(self, pos, size=None):
        """Map world pos to pixel in room-centered ego map view. 5x5 extent centered on current room;
        view swaps when agent changes rooms."""
        room = self._get_current_room_for_ego_map()
        return self._world_to_ego_map_pixel_for_room(pos, room, size)

    def _world_to_full_pixel(self, pos, size=None):
        """Map world pos to pixel in world-centered map view. Fixed extent [0,15]x[0,15];
        map does not follow agent."""
        sx = size if size is not None else self.img_size
        proj = self._full_projection_cache.get(sx)
        if proj is None:
            # Fixed world extent centered on map center
            half_extent = MAP_VIEW_EXTENT / 2
            view_low_x = MAP_CENTER - half_extent
            view_low_y = MAP_CENTER - half_extent
            world_w = MAP_VIEW_EXTENT
            world_h = MAP_VIEW_EXTENT
            scale = (sx - 2) / max(world_w, world_h)
            scaled_w = world_w * scale
            scaled_h = world_h * scale
            pad_x = max(0.0, (sx - 2 - scaled_w) / 2)
            pad_y = max(0.0, (sx - 2 - scaled_h) / 2)
            proj = (view_low_x, view_low_y, scale, pad_x, pad_y, scaled_h, world_h)
            self._full_projection_cache[sx] = proj
        view_low_x, view_low_y, scale, pad_x, pad_y, scaled_h, world_h = proj
        px = int((pos[0] - view_low_x) * scale + 1 + pad_x)
        norm_y = (pos[1] - view_low_y) / world_h
        py = int(1 + pad_y + (1 - norm_y) * scaled_h)
        return (np.clip(px, 0, sx - 1), np.clip(py, 0, sx - 1))

    def _draw_arm_on_surface(self, screen, world_to_pixel_fn, line_w=2):
        """Draw arm - simple two-segment lines (manipulation only)."""
        import pygame
        elbow_x = self._state[0] + self.arm_len_upper * np.cos(self._arm_angle)
        elbow_y = self._state[1] + self.arm_len_upper * np.sin(self._arm_angle)
        gripper_pos = self._compute_gripper_pos()
        p0 = world_to_pixel_fn(self._state)
        p_elbow = world_to_pixel_fn(np.array([elbow_x, elbow_y]))
        p1 = world_to_pixel_fn(gripper_pos)
        pygame.draw.line(screen, (120, 125, 135), p0, p_elbow, max(1, line_w))
        pygame.draw.line(screen, (120, 125, 135), p_elbow, p1, max(1, line_w))

    def _draw_prior_on_surface(self, screen, world_to_pixel_fn, radius_scale=1.0, size=None, view_bounds=None):
        """Draw prior/possible locations: same pixel size as robot in map view.
        When size is given (map view), uses r = max(3, size // 16) to match robot exactly.
        view_bounds: when provided ((x_lo,y_lo),(x_hi,y_hi)), only draw points within that rect."""
        import pygame
        if self._prior_draw_sample is not None:
            locs = self._prior_draw_sample
        elif self._possible_locations:
            locs = self._build_prior_draw_sample(self._possible_locations)
        else:
            locs = []
        if len(locs) == 0:
            return
        if size is not None:
            r = max(3, size // 16)
        else:
            r = max(3, int(radius_scale * 4))
        color = (200, 130, 70)
        brush_key = (r, color)
        brush = self._prior_brush_cache.get(brush_key)
        if brush is None:
            brush = pygame.Surface((r * 2 + 2, r * 2 + 2), pygame.SRCALPHA)
            brush.fill((0, 0, 0, 0))
            pygame.draw.circle(brush, (*color, 255), (r + 1, r + 1), r)
            self._prior_brush_cache[brush_key] = brush
        for pt in locs:
            pos = np.asarray(pt, dtype=np.float64).reshape(2)
            room = self._room_containing_point(pos)
            if room is None:
                continue
            if view_bounds is not None:
                (vx_lo, vy_lo), (vx_hi, vy_hi) = view_bounds
                if not (vx_lo <= pos[0] <= vx_hi and vy_lo <= pos[1] <= vy_hi):
                    continue
            center = world_to_pixel_fn(pos)
            cx, cy = int(center[0]), int(center[1])
            screen.blit(brush, (cx - r - 1, cy - r - 1))

    def _target_render_color(self):
        if (
            self._visible_location_colors is not None
            and self._target_color_idx is not None
            and 0 <= self._target_color_idx < len(self._visible_location_colors)
        ):
            return self._visible_location_colors[self._target_color_idx]
        return (200, 40, 40)

    def _draw_visible_locations_on_surface(self, screen, world_to_pixel_fn, size=None, view_bounds=None):
        """Draw the final colored goal locations, independent of hidden-target particles."""
        import pygame
        if not self._visible_locations or not self._visible_location_colors:
            return
        r = max(3, (size if size is not None else self.img_size) // 16)
        for loc, color in zip(self._visible_locations, self._visible_location_colors):
            pos = np.asarray(loc, dtype=np.float64).flatten()[:2]
            if view_bounds is not None:
                (vx_lo, vy_lo), (vx_hi, vy_hi) = view_bounds
                if not (vx_lo <= pos[0] <= vx_hi and vy_lo <= pos[1] <= vy_hi):
                    continue
            pt = world_to_pixel_fn(pos)
            pygame.draw.circle(screen, (35, 35, 40), (pt[0] + 1, pt[1] + 1), r + 1)
            pygame.draw.circle(screen, color, pt, r)
            pygame.draw.circle(screen, (255, 255, 255), pt, max(2, r * 2 // 3), 1)

    def _build_ego_static_surface(self, sx, room):
        """Build static layer for ego map (rooms, walls, prior). Cached per (sx, room_idx)."""
        _ensure_pygame()
        import pygame
        ego_pixel = lambda pos: self._world_to_ego_map_pixel_for_room(pos, room, sx)
        surf = pygame.Surface((sx, sx))
        surf.fill((22, 24, 28))
        (x_lo, y_lo), (x_hi, y_hi) = room
        room_center = ((x_lo + x_hi) / 2, (y_lo + y_hi) / 2)
        half_extent = EGO_MAP_EXTENT / 2
        view_lo = (room_center[0] - half_extent, room_center[1] - half_extent)
        view_hi = (room_center[0] + half_extent, room_center[1] + half_extent)

        def _rect_overlaps_view(r):
            (rx_lo, ry_lo), (rx_hi, ry_hi) = r
            return not (rx_hi < view_lo[0] or rx_lo > view_hi[0] or ry_hi < view_lo[1] or ry_lo > view_hi[1])

        room_colors = [(125, 130, 140), (115, 120, 130)]
        for ri, r in enumerate(self.rooms):
            if not _rect_overlaps_view(r):
                continue
            (xl, yl), (xh, yh) = r
            p_tl = ego_pixel(np.array([xl, yh]))
            p_br = ego_pixel(np.array([xh, yl]))
            x0, x1 = min(p_tl[0], p_br[0]), max(p_tl[0], p_br[0])
            y0, y1 = min(p_tl[1], p_br[1]), max(p_tl[1], p_br[1])
            rect = pygame.Rect(x0, y0, x1 - x0, y1 - y0).clip(surf.get_rect())
            if rect.width > 0 and rect.height > 0:
                pygame.draw.rect(surf, room_colors[ri % len(room_colors)], rect)

        wall_w = 2
        for wall in self.walls:
            (w0, w1) = wall
            p0 = ego_pixel(np.array(w0))
            p1 = ego_pixel(np.array(w1))
            pygame.draw.line(surf, (220, 222, 228), p0, p1, wall_w)

        # Egocentric only: explicit door openings (brown); full map keeps teal doorway overlay as-is
        door_brown = (118, 77, 46)
        door_line_w = max(4, sx // 18)
        eps = 0.05
        for door in self.doors:
            (d0, d1) = door
            (dx0, dy0), (dx1, dy1) = d0, d1
            if abs(dx0 - dx1) < 1e-6:
                door_bounds = ((dx0 - eps, min(dy0, dy1)), (dx0 + eps, max(dy0, dy1)))
            else:
                door_bounds = ((min(dx0, dx1), dy0 - eps), (max(dx0, dx1), dy0 + eps))
            if not _rect_overlaps_view(door_bounds):
                continue
            p0 = ego_pixel(np.array(d0, dtype=np.float64))
            p1 = ego_pixel(np.array(d1, dtype=np.float64))
            pygame.draw.line(surf, door_brown, p0, p1, door_line_w)

        if self.unseen_targ and (self._prior_draw_sample is not None or self._possible_locations):
            self._draw_prior_on_surface(surf, ego_pixel, size=sx, view_bounds=(view_lo, view_hi))
        return surf

    def _render_egocentric(self, size=None):
        """Render room-centered map view: 5x5 extent centered on current room; swaps when agent changes rooms.
        View circle (view_range) in faint yellow at agent position, clipped to the current room. Static layer cached when room unchanged."""
        _ensure_pygame()
        import pygame

        sx = size if size is not None else self.img_size
        if self._screen_ego is None or self._screen_ego.get_width() != sx:
            self._screen_ego = pygame.Surface((sx, sx))

        screen = self._screen_ego
        room = self._get_current_room_for_ego_map()
        room_idx = 0
        for ri, r in enumerate(self.rooms):
            if r == room:
                room_idx = ri
                break
        ego_pixel = lambda pos: self._world_to_ego_map_pixel_for_room(pos, room, sx)
        (x_lo, y_lo), (x_hi, y_hi) = room
        room_center = ((x_lo + x_hi) / 2, (y_lo + y_hi) / 2)
        half_extent = EGO_MAP_EXTENT / 2
        view_lo = (room_center[0] - half_extent, room_center[1] - half_extent)
        view_hi = (room_center[0] + half_extent, room_center[1] + half_extent)

        # Cache static layer per (sx, room_idx); rebuild only when room changes
        cache_key = (sx, room_idx)
        if cache_key not in self._ego_static_cache:
            self._ego_static_cache[cache_key] = self._build_ego_static_surface(sx, room)
        screen.blit(self._ego_static_cache[cache_key], (0, 0))

        self._draw_visible_locations_on_surface(screen, ego_pixel, size=sx, view_bounds=(view_lo, view_hi))

        # Target as "!" (only when in same room and within view_range - walls block vision)
        r = max(3, sx // 16)
        if self._point_in_view_from(self._target, self._state) and _rect_contains_point((view_lo, view_hi), self._target):
            pt = ego_pixel(self._target)
            cx, cy = int(pt[0]), int(pt[1])
            stem_w = max(2, r // 3)
            stem_h = max(4, int(1.25 * r))
            gap = max(2, r // 6)
            dot_r = max(2, r // 3)
            total_h = stem_h + gap + 2 * dot_r
            y0 = cy - total_h // 2
            dot_cy = y0 + stem_h + gap + dot_r
            if self.is_manipulation:
                stem_c, dot_c = (40, 180, 40), (0, 150, 0)
            else:
                stem_c = dot_c = self._target_render_color()
            pygame.draw.rect(screen, (255, 255, 255), (cx - stem_w // 2 - 1, y0 - 1, stem_w + 2, stem_h + 2))
            pygame.draw.circle(screen, (255, 255, 255), (cx, dot_cy), dot_r + 1)
            pygame.draw.rect(screen, stem_c, (cx - stem_w // 2, y0, stem_w, stem_h))
            pygame.draw.circle(screen, dot_c, (cx, dot_cy), dot_r)

        # Robot position in room (agent moves within fixed room view)
        pr = ego_pixel(self._state)
        r_body = max(4, sx // 16)

        # Faint yellow filled circle: view_range around robot, clipped to current room (no bleed through walls)
        world_scale = (sx - 2) / EGO_MAP_EXTENT
        view_radius_px = int(self.view_range * world_scale)
        if view_radius_px > 2:
            circle_key = view_radius_px
            s = self._ego_view_circle_cache.get(circle_key)
            if s is None:
                s = pygame.Surface((view_radius_px * 2 + 4, view_radius_px * 2 + 4), pygame.SRCALPHA)
                pygame.draw.circle(s, (240, 220, 100, 60), (view_radius_px + 2, view_radius_px + 2), view_radius_px, 0)
                self._ego_view_circle_cache[circle_key] = s
            blit_pos = (pr[0] - view_radius_px - 2, pr[1] - view_radius_px - 2)
            clip_key = (sx, room)
            room_px_rect = self._ego_room_clip_cache.get(clip_key)
            if room_px_rect is None:
                (rx_lo, ry_lo), (rx_hi, ry_hi) = room
                p_tl = ego_pixel(np.array([rx_lo, ry_hi]))
                p_br = ego_pixel(np.array([rx_hi, ry_lo]))
                rx0, rx1 = min(p_tl[0], p_br[0]), max(p_tl[0], p_br[0])
                ry0, ry1 = min(p_tl[1], p_br[1]), max(p_tl[1], p_br[1])
                room_px_rect = pygame.Rect(
                    int(rx0), int(ry0), max(0, int(rx1 - rx0)), max(0, int(ry1 - ry0))
                ).clip(screen.get_rect())
                self._ego_room_clip_cache[clip_key] = room_px_rect
            prev_clip = screen.get_clip()
            screen.set_clip(room_px_rect)
            screen.blit(s, blit_pos)
            screen.set_clip(prev_clip)

        # Robot at ego_pixel(self._state)
        pygame.draw.circle(screen, (45, 48, 52), (pr[0] + 1, pr[1] + 1), r_body)
        pygame.draw.circle(screen, (140, 145, 155), pr, r_body)
        pygame.draw.circle(screen, (195, 200, 210), (pr[0] - 1, pr[1] - 1), max(2, r_body - 2))
        eye_off = r_body // 4
        eye_r = max(2, r_body // 4)
        pygame.draw.circle(screen, (220, 225, 235), (pr[0] - eye_off, pr[1] - eye_off), eye_r)
        pygame.draw.circle(screen, (220, 225, 235), (pr[0] + eye_off, pr[1] - eye_off), eye_r)
        travel = self._state - self._prev_state if self._prev_state is not None else np.zeros(2)
        n = np.linalg.norm(travel) + 1e-9
        dx, dy = (travel[0] / n, -travel[1] / n) if n > 1e-6 else (0.0, 0.0)
        if dy > 0:
            dy *= 1.8
        p_off = max(1, eye_r * 2 // 3)
        pl = (int(pr[0] - eye_off + dx * p_off), int(pr[1] - eye_off + dy * p_off))
        pr_eye = (int(pr[0] + eye_off + dx * p_off), int(pr[1] - eye_off + dy * p_off))
        pygame.draw.circle(screen, (25, 28, 32), pl, max(1, eye_r // 2))
        pygame.draw.circle(screen, (25, 28, 32), pr_eye, max(1, eye_r // 2))

        # Object/obstacles (manipulation)
        if self.is_manipulation:
            if self._holding:
                obj_pos = self._compute_gripper_pos()
            else:
                obj_pos = self._object_pos
            if _rect_contains_point((view_lo, view_hi), obj_pos):
                po = ego_pixel(obj_pos)
                r_obj = max(4, sx // 16)
                pygame.draw.circle(screen, (255, 180, 50), po, r_obj)
                pygame.draw.circle(screen, (255, 200, 100), po, max(2, r_obj * 2 // 3))
            if self._obstacle_positions:
                for obs_pos in self._obstacle_positions:
                    if _rect_contains_point((view_lo, view_hi), obs_pos):
                        po = ego_pixel(obs_pos)
                        r_obs = max(4, sx // 16)
                        pygame.draw.circle(screen, (200, 40, 40), po, r_obs)
                        pygame.draw.circle(screen, (255, 80, 80), po, max(2, r_obs * 2 // 3))
            self._draw_arm_on_surface(screen, ego_pixel, line_w=2)
        elif self._obstacle_positions:
            # Navigation-only immovable obstacles: egocentric view only (not drawn on full map)
            for obs_pos in self._obstacle_positions:
                if _rect_contains_point((view_lo, view_hi), obs_pos):
                    po = ego_pixel(obs_pos)
                    r_obs = max(4, sx // 16)
                    pygame.draw.circle(screen, (200, 40, 40), po, r_obs)
                    pygame.draw.circle(screen, (255, 80, 80), po, max(2, r_obs * 2 // 3))

        return _surface_to_array(screen)

    def _build_full_static_surface(self, size):
        """Build static layer for world-centered map view: floor, walls, prior, target."""
        _ensure_pygame()
        import pygame
        sx = size
        full_pixel = lambda pos: self._world_to_full_pixel(pos, size=sx)
        surf = pygame.Surface((sx, sx))
        surf.fill((22, 24, 28))

        # View bounds: fixed world extent (matches _world_to_full_pixel)
        half_extent = MAP_VIEW_EXTENT / 2
        view_lo = (MAP_CENTER - half_extent, MAP_CENTER - half_extent)
        view_hi = (MAP_CENTER + half_extent, MAP_CENTER + half_extent)

        def _rect_overlaps_view(r):
            (rx_lo, ry_lo), (rx_hi, ry_hi) = r
            return not (rx_hi < view_lo[0] or rx_lo > view_hi[0] or ry_hi < view_lo[1] or ry_lo > view_hi[1])

        # Plain solid floor per room (only rooms overlapping view)
        room_colors = [(125, 130, 140), (115, 120, 130)]
        for ri, room in enumerate(self.rooms):
            if not _rect_overlaps_view(room):
                continue
            (x_lo, y_lo), (x_hi, y_hi) = room
            p_tl = full_pixel(np.array([x_lo, y_hi]))
            p_br = full_pixel(np.array([x_hi, y_lo]))
            x0, x1 = min(p_tl[0], p_br[0]), max(p_tl[0], p_br[0])
            y0, y1 = min(p_tl[1], p_br[1]), max(p_tl[1], p_br[1])
            rect = pygame.Rect(x0, y0, x1 - x0, y1 - y0).clip(surf.get_rect())
            if rect.width > 0 and rect.height > 0:
                pygame.draw.rect(surf, room_colors[ri % len(room_colors)], rect)

        wall_w = 2
        for wall in self.walls:
            (w0, w1) = wall
            p0 = full_pixel(np.array(w0))
            p1 = full_pixel(np.array(w1))
            pygame.draw.line(surf, (255, 255, 255), p0, p1, wall_w)

        # Highlight doorway regions: door opening + 1.0 unit in perpendicular direction each side
        DOORWAY_EXTENT = 1.0
        for door in self.doors:
            (d0, d1) = door
            (dx0, dy0), (dx1, dy1) = d0, d1
            if abs(dx0 - dx1) < 1e-6:
                # Vertical door: extend in x (perpendicular)
                x_lo = min(dx0, dx1) - DOORWAY_EXTENT
                x_hi = max(dx0, dx1) + DOORWAY_EXTENT
                y_lo = min(dy0, dy1)
                y_hi = max(dy0, dy1)
            else:
                # Horizontal door: extend in y (perpendicular)
                x_lo = min(dx0, dx1)
                x_hi = max(dx0, dx1)
                y_lo = min(dy0, dy1) - DOORWAY_EXTENT
                y_hi = max(dy0, dy1) + DOORWAY_EXTENT
            doorway_rect = ((x_lo, y_lo), (x_hi, y_hi))
            if not _rect_overlaps_view(doorway_rect):
                continue
            p_tl = full_pixel(np.array([x_lo, y_hi]))
            p_br = full_pixel(np.array([x_hi, y_lo]))
            x0, x1 = min(p_tl[0], p_br[0]), max(p_tl[0], p_br[0])
            y0, y1 = min(p_tl[1], p_br[1]), max(p_tl[1], p_br[1])
            rect = pygame.Rect(x0, y0, x1 - x0, y1 - y0).clip(surf.get_rect())
            if rect.width > 0 and rect.height > 0:
                overlay = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
                overlay.fill((80, 180, 180, 140))  # teal doorway highlight, ~55% opacity
                surf.blit(overlay, (rect.x, rect.y))

        # Target and prior drawn dynamically in _render_full_map (depend on robot pos for same-room)
        return surf

    def _render_full_map(self, size=None):
        """Render world-centered map view. Fixed extent; does not follow agent."""
        _ensure_pygame()
        import pygame

        sx = size if size is not None else self.img_size
        full_pixel = lambda pos: self._world_to_full_pixel(pos, size=sx)
        if self._screen_full is None or self._screen_full.get_width() != sx:
            self._screen_full = pygame.Surface((sx, sx))

        # Cache static layer (invalidated on reset via _full_static_cache.clear())
        cache_key = (sx,)
        if cache_key not in self._full_static_cache:
            self._full_static_cache[cache_key] = self._build_full_static_surface(sx)
        static_surf = self._full_static_cache[cache_key]
        self._screen_full.blit(static_surf, (0, 0))

        screen = self._screen_full
        # Highlight current room (robot location) with semi-transparent overlay so prior shows through
        for ri, room in enumerate(self.rooms):
            if _rect_contains_point(room, self._state):
                (x_lo, y_lo), (x_hi, y_hi) = room
                p_tl = full_pixel(np.array([x_lo, y_hi]))
                p_br = full_pixel(np.array([x_hi, y_lo]))
                x0, x1 = min(p_tl[0], p_br[0]), max(p_tl[0], p_br[0])
                y0, y1 = min(p_tl[1], p_br[1]), max(p_tl[1], p_br[1])
                rect = pygame.Rect(x0, y0, x1 - x0, y1 - y0).clip(screen.get_rect())
                if rect.width > 0 and rect.height > 0:
                    overlay_key = (rect.width, rect.height, (240, 220, 100, 95))
                    overlay = self._full_room_overlay_cache.get(overlay_key)
                    if overlay is None:
                        overlay = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
                        overlay.fill((240, 220, 100, 95))  # yellow highlight, ~37% opacity
                        self._full_room_overlay_cache[overlay_key] = overlay
                    screen.blit(overlay, (rect.x, rect.y))
                break

        # Robot in map view
        r = max(3, sx // 16)
        pr = full_pixel(self._state)
        pygame.draw.circle(screen, (45, 48, 52), (pr[0] + 1, pr[1] + 1), r + 1)
        pygame.draw.circle(screen, (140, 145, 155), pr, r + 1)
        pygame.draw.circle(screen, (195, 200, 210), (pr[0] - 1, pr[1] - 1), r)
        eye_r = max(2, r // 3)
        eye_off = r // 4
        pygame.draw.circle(screen, (220, 225, 235), (pr[0] - eye_off, pr[1] - eye_off), eye_r)
        pygame.draw.circle(screen, (220, 225, 235), (pr[0] + eye_off, pr[1] - eye_off), eye_r)
        travel = self._state - self._prev_state if self._prev_state is not None else np.zeros(2)
        n = np.linalg.norm(travel) + 1e-9
        dx, dy = (travel[0] / n, -travel[1] / n) if n > 1e-6 else (0.0, 0.0)
        if dy > 0:
            dy *= 1.8
        p_off = max(1, eye_r * 2 // 3)
        pl = (int(pr[0] - eye_off + dx * p_off), int(pr[1] - eye_off + dy * p_off))
        pr_eye = (int(pr[0] + eye_off + dx * p_off), int(pr[1] - eye_off + dy * p_off))
        pygame.draw.circle(screen, (25, 28, 32), pl, max(1, eye_r // 2))
        pygame.draw.circle(screen, (25, 28, 32), pr_eye, max(1, eye_r // 2))

        if self.is_manipulation:
            self._draw_arm_on_surface(screen, full_pixel, line_w=2)

        # Target and prior: drawn dynamically each frame (same-room check depends on current robot pos)
        r = max(3, sx // 16)
        half_extent = MAP_VIEW_EXTENT / 2
        view_lo = (MAP_CENTER - half_extent, MAP_CENTER - half_extent)
        view_hi = (MAP_CENTER + half_extent, MAP_CENTER + half_extent)
        if self.unseen_targ and (self._prior_draw_sample is not None or self._possible_locations):
            self._draw_prior_on_surface(screen, full_pixel, size=sx, view_bounds=None)
        self._draw_visible_locations_on_surface(screen, full_pixel, size=sx, view_bounds=None)
        # if self._point_in_view_from(self._target, self._state) and _rect_contains_point((view_lo, view_hi), self._target):
        #     pt = full_pixel(self._target)
        #     if self.is_manipulation:
        #         pygame.draw.circle(screen, (40, 180, 40), pt, r)
        #         pygame.draw.circle(screen, (255, 255, 255), pt, r * 2 // 3)
        #         pygame.draw.circle(screen, (0, 150, 0), pt, max(1, r // 3))
        #     else:
        #         target_color = self._target_render_color()
        #         pygame.draw.circle(screen, target_color, pt, r)
        #         pygame.draw.circle(screen, (255, 255, 255), pt, r * 2 // 3)
        #         pygame.draw.circle(screen, target_color, pt, max(1, r // 3))

        return _surface_to_array(screen)

    def render(self, obs_res=False):
        """Return both images side by side. obs_res=True uses obs_size; else img_size."""
        if obs_res:
            ego = self._render_egocentric(self.obs_size)
            full = self._render_full_map(self.obs_size)
        else:
            ego = self._render_egocentric(self.img_size)
            full = self._render_full_map(self.img_size)
        return np.concatenate([ego, full], axis=1).astype(np.uint8)

    def close(self):
        self._screen_ego = None
        self._screen_full = None
        self._clear_render_caches()

    def __getstate__(self):
        """Exclude pygame Surfaces for pickle (recreated on next render)."""
        state = self.__dict__.copy()
        state["_screen_ego"] = None
        state["_screen_full"] = None
        state["_full_static_cache"] = {}
        state["_ego_static_cache"] = {}
        state["_full_projection_cache"] = {}
        state["_ego_projection_cache"] = {}
        state["_ego_room_clip_cache"] = {}
        state["_ego_view_circle_cache"] = {}
        state["_prior_brush_cache"] = {}
        state["_full_room_overlay_cache"] = {}
        return state


class Nav2DRoomsEnv8RoomProcUnseenWallAvoid(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 0.3 step size, 6-12 procedurally generated rooms, wall avoidance."""
    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=4,
            procgen_map_maxnum=8,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            wall_avoid=True,
            img_size=128,
            **kwargs,
        )


class Nav2DRoomsEnv3To6RoomProcUnseenWallAvoid(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 0.3 step size, 3-6 procedurally generated rooms, wall avoidance."""

    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=3,
            procgen_map_maxnum=6,
            procgen_guarantee_room_count=True,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            wall_avoid=True,
            img_size=128,
            max_steps=150,
            **kwargs,
        )


class Nav2DRoomsEnv3To6RoomProcUnseenWallAvoidNoSearch(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 0.3 step size, 3-6 procedurally generated rooms, wall avoidance."""

    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=3,
            procgen_map_maxnum=6,
            procgen_guarantee_room_count=True,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            wall_avoid=True,
            img_size=128,
            max_steps=150,
            no_search_reward=True,
            **kwargs,
        )


class Nav2DRoomsEnv6To12RoomProcUnseenWallAvoid(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 0.3 step size, exactly 6-12 procedurally generated rooms (guaranteed), wall avoidance."""

    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=6,
            procgen_map_maxnum=12,
            procgen_guarantee_room_count=True,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            wall_avoid=True,
            img_size=128,
            **kwargs,
        )


class Nav2DRoomsEnv3To6Room4ObsWallAvoid(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 3–6 rooms, wall avoidance, four immovable obstacles."""

    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=3,
            procgen_map_maxnum=6,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            wall_avoid=True,
            num_obstacles=2,
            img_size=128,
            max_steps=250,
            **kwargs,
        )


class Nav2DRoomsEnv8RoomProcUnseen(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 0.3 step size, 6-12 procedurally generated rooms."""

    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=4,
            procgen_map_maxnum=8,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            img_size=128,
            **kwargs,
        )


class Nav2DRoomsEnv8RoomProcUnseenWaypoint(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 0.3 step size, 6-12 procedurally generated rooms, waypoint reward."""
    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=4,
            procgen_map_maxnum=8,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            waypoint_reward=True,
            img_size=128,
            **kwargs,
        )


class Nav2DRoomsEnv8RoomProcUnseenWallAvoidWaypoint(Nav2DRoomsEnv):
    """Pure navigation, unseen target, 0.3 step size, 6-12 procedurally generated rooms, wall avoidance + waypoint reward."""
    def __init__(self, **kwargs):
        super().__init__(
            procgen_map_minnum=4,
            procgen_map_maxnum=8,
            unseen_targ=True,
            is_manipulation=False,
            movement_step_size=0.3,
            wall_avoid=True,
            waypoint_reward=True,
            img_size=128,
            **kwargs,
        )


if __name__ == "__main__":
    # Quick smoke test
    env = Nav2DRoomsEnv(max_steps=10)
    obs, _ = env.reset(seed=0)
    print("obs shape:", obs.shape, "state:", env.get_state())
    for _ in range(5):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
    print("after 5 steps:", env.get_state(), "reward:", r)
    frame = env.render()
    print("render shape:", frame.shape)
