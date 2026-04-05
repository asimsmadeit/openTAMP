"""
Wrapper for Nav2DRoomsEnv8RoomProcUnseen that adds aux_targets for auxiliary loss training.
Uses _prior_particles, _prior_is_visited, and _target_seen_this_episode from the parent env.
"""

import numpy as np
from opentamp.envs.nav_2d_rooms_env import Nav2DRoomsEnv8RoomProcUnseen


class Nav2DAuxEnvWrapper(Nav2DRoomsEnv8RoomProcUnseen):
    """
    Wrapper that adds aux_targets to step() info for auxiliary prediction training.
    aux_targets (categorical 0/1):
        should_switch_room: 1 if <5% of current room's prior particles remain unvisited
        has_seen_target: 1 if the agent has ever seen the target this episode
    """

    SWITCH_ROOM_THRESHOLD = 0.05  # switch when <5% of room left to explore

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        should_switch = self._compute_should_switch_room()
        has_seen = int(getattr(self, "_target_seen_this_episode", False))

        info["aux_targets"] = {
            "should_switch_room": should_switch,
            "has_seen_target": has_seen,
        }
        return obs, reward, terminated, truncated, info

    def _compute_should_switch_room(self):
        """Return 1 if <5% of current room's particles are unvisited (time to switch), else 0."""
        if (
            self._prior_particles is None
            or len(self._prior_particles) == 0
            or self._prior_is_visited is None
            or len(self._prior_is_visited) != len(self._prior_particles)
        ):
            return 0

        current_room = self._room_containing_point(self._state)
        if current_room is None:
            return 1  # not in any room — should move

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
            return 1  # no particles in room — should switch

        visited = np.array(self._prior_is_visited, dtype=bool)
        unvisited_in_room = np.sum(~visited & in_current_room)
        fraction_remaining = float(unvisited_in_room / room_particles_count)

        return int(fraction_remaining < self.SWITCH_ROOM_THRESHOLD)
