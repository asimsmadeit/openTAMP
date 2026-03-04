"""
Wrapper for Nav2DRoomsEnv8RoomProcUnseen that adds aux_targets for auxiliary loss training.
Uses _prior_particles and _prior_is_visited from the parent env.
"""

import numpy as np
from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv8RoomProcUnseen


class Nav2DAuxEnvWrapper(Nav2DRoomsEnv8RoomProcUnseen):
    """
    Wrapper that adds aux_targets to step() info for auxiliary prediction training.
    Requires unseen_targ=True (default for Nav2DRoomsEnv8RoomProcUnseen).
    aux_targets:
        pct_explored_current_room (0-1): fraction of prior particles visited in agent's current room
        pct_explored_total (0-1): fraction of all prior particles visited across all rooms
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        pct_current, pct_total = self._compute_pct_explored()
        info["aux_targets"] = {
            "pct_explored_current_room": pct_current,
            "pct_explored_total": pct_total,
        }
        return obs, reward, terminated, truncated, info

    def _compute_pct_explored(self):
        """Return (pct_explored_current_room, pct_explored_total) in [0, 1]."""
        if (
            self._prior_particles is None
            or len(self._prior_particles) == 0
            or self._prior_is_visited is None
            or len(self._prior_is_visited) != len(self._prior_particles)
        ):
            return 0.0, 0.0

        total_particles = len(self._prior_particles)
        total_seen = sum(self._prior_is_visited)
        pct_total = float(total_seen / total_particles) if total_particles > 0 else 0.0

        current_room = self._room_containing_point(self._state)
        if current_room is None:
            pct_current = 1.0  # not in any room (edge case)
            return pct_current, pct_total

        (x_lo, y_lo), (x_hi, y_hi) = current_room
        eps = 1e-6
        in_current_room = (
            (self._prior_particles[:, 0] >= x_lo - eps)
            & (self._prior_particles[:, 0] <= x_hi + eps)
            & (self._prior_particles[:, 1] >= y_lo - eps)
            & (self._prior_particles[:, 1] <= y_hi + eps)
        )
        room_particles_count = np.sum(in_current_room)
        if room_particles_count == 0:
            pct_current = 1.0
        else:
            visited = np.array(self._prior_is_visited, dtype=bool)
            seen_in_room = np.sum(visited & in_current_room)
            pct_current = float(seen_in_room / room_particles_count)

        return pct_current, pct_total
