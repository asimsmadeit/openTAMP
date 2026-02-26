"""
Experimental floorplan env wrapper for RPPO baseline.
Wraps FloorplanEnvTworoom and adds aux_targets to info for auxiliary prediction training.
"""

from opentamp.envs.floorplan_env_tworoom_new import FloorplanEnvTworoom


class FloorplanEnvWrapper(FloorplanEnvTworoom):
    """
    Wrapper that adds aux_targets to step() info for auxiliary loss training.
    aux_targets: room_index (0 or 1), target_seen (0 or 1)
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        # Add auxiliary targets for representation learning
        # room_index: 0 if in left room (x <= 8), 1 if in right room
        room_index = 0 if self.position[0] <= 8.0 else 1
        target_seen = 1.0 if getattr(self, "has_seen_target", False) else 0.0
        info["aux_targets"] = {
            "room_index": room_index,
            "target_seen": target_seen,
        }
        return obs, reward, terminated, truncated, info
