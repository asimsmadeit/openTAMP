"""
Experimental floorplan env wrapper for RPPO baseline.
Wraps FloorplanEnvTworoom and adds aux_targets to info for auxiliary prediction training.
"""

import numpy as np
from opentamp.envs.floorplan_env_tworoom_new import FloorplanEnvTworoom


class FloorplanEnvWrapper(FloorplanEnvTworoom):
    """
    Wrapper that adds aux_targets to step() info for auxiliary loss training.
    aux_targets (categorical 0/1):
        should_switch_room: 1 if <5% of current room's particles remain unvisited
        has_seen_target: 1 if the agent has ever seen the target this episode
    """

    SWITCH_ROOM_THRESHOLD = 0.05

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self._has_seen_target = False
        return result

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        # Track if target has ever been seen (check parent env attribute)
        if getattr(self, "_target_visible", False) or getattr(self, "target_visible", False):
            self._has_seen_target = True

        in_left_room = self.position[0] <= 8.0
        should_switch = self._compute_should_switch_room(in_left_room)
        has_seen = int(getattr(self, "_has_seen_target", False))

        info["aux_targets"] = {
            "should_switch_room": should_switch,
            "has_seen_target": has_seen,
        }
        return obs, reward, terminated, truncated, info

    def _compute_should_switch_room(self, in_left_room: bool):
        """Return 1 if <5% of current room's particles are unvisited (time to switch), else 0."""
        if not hasattr(self, "particles") or self.particles is None or len(self.particles) == 0:
            return 0
        if not hasattr(self, "seen_particle_mask") or self.seen_particle_mask is None:
            return 0

        if in_left_room:
            in_current_room = self.particles[:, 0] <= 8.0
        else:
            in_current_room = self.particles[:, 0] >= 8.0

        room_particles_count = np.sum(in_current_room)
        if room_particles_count == 0:
            return 1

        unvisited_in_room = np.sum(~self.seen_particle_mask & in_current_room)
        fraction_remaining = float(unvisited_in_room / room_particles_count)

        return int(fraction_remaining < self.SWITCH_ROOM_THRESHOLD)
