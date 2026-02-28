"""
Experimental floorplan env wrapper for RPPO baseline.
Wraps FloorplanEnvTworoom and adds aux_targets to info for auxiliary prediction training.
"""

import numpy as np
from opentamp.envs.floorplan_env_tworoom_new import FloorplanEnvTworoom


class FloorplanEnvWrapper(FloorplanEnvTworoom):
    """
    Wrapper that adds aux_targets to step() info for auxiliary loss training.
    aux_targets:
        pct_explored_current_room (0-1): fraction of particles visited in agent's current room
        pct_explored_total (0-1): fraction of all particles visited across all rooms
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        in_left_room = self.position[0] <= 8.0
        pct_current, pct_total = self._compute_pct_explored(in_left_room)

        info["aux_targets"] = {
            "pct_explored_current_room": pct_current,
            "pct_explored_total": pct_total,
        }
        return obs, reward, terminated, truncated, info

    def _compute_pct_explored(self, in_left_room: bool):
        """Return (pct_explored_current_room, pct_explored_total) in [0, 1]."""
        if not hasattr(self, "particles") or self.particles is None or len(self.particles) == 0:
            return 0.0, 0.0
        if not hasattr(self, "seen_particle_mask") or self.seen_particle_mask is None:
            return 0.0, 0.0

        total_particles = len(self.particles)
        total_seen = np.sum(self.seen_particle_mask)
        pct_total = float(total_seen / total_particles) if total_particles > 0 else 0.0

        if in_left_room:
            in_current_room = self.particles[:, 0] <= 8.0
        else:
            in_current_room = self.particles[:, 0] >= 8.0

        room_particles_count = np.sum(in_current_room)
        if room_particles_count == 0:
            pct_current = 1.0
        else:
            seen_in_room = np.sum(self.seen_particle_mask & in_current_room)
            pct_current = float(seen_in_room / room_particles_count)

        return pct_current, pct_total
