from gym import Env
from gym import spaces
import numpy as np
from typing import Any, Dict, Tuple, Optional

# ProcTHOR / AI2-THOR imports
from ai2thor.controller import Controller
import prior


class ProcThorGymEnv(Env):
    """Basic Gym-style environment wrapping an AI2-THOR/ProcTHOR simulator.

    This template loads a random house from the procthor-10k dataset on reset and exposes
    a minimal action space to move the agent ahead or rotate left/right.

    Observations: simple RGB array from current camera.
    Actions: discrete {0: MoveAhead, 1: RotateLeft, 2: RotateRight}.
    """

    metadata = {"render.modes": ["rgb_array"]}

    def __init__(self,
                 grid_size: float = 0.25,
                 move_distance: float = 0.25,
                 rotate_degrees: float = 30.0,
                 seed: Optional[int] = None) -> None:
        super().__init__()
        self.grid_size = float(grid_size)
        self.move_distance = float(move_distance)
        self.rotate_degrees = float(rotate_degrees)
        self.rng = np.random.default_rng(seed)

        # Discrete action space: 0=MoveAhead, 1=RotateLeft, 2=RotateRight
        self.action_space = spaces.Discrete(3)

        # Observation space: RGB frame 300x300x3 uint8 (typical default). We will lazily init after first frame.
        self.observation_space = spaces.Box(low=0, high=255, shape=(300, 300, 3), dtype=np.uint8)

        # Simulator state
        self.controller: Optional[Controller] = None
        self.current_frame: Optional[np.ndarray] = None
        self.dataset = prior.load_dataset("procthor-10k")

        # Bookkeeping
        self.num_steps: int = 0
        self.max_steps: int = 500

    # Gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> np.ndarray:
        if seed is not None:
            # Reseed rng if provided per-gym call
            self.rng = np.random.default_rng(seed)

        # Lazy-create controller if needed
        if self.controller is None:
            self.controller = Controller()

        # Sample a random house from dataset (train split)
        house_idx = int(self.rng.integers(0, 10000))
        house = self.dataset['train'][house_idx]

        # Reset scene to selected house and initialize
        self.controller.reset(scene=house)
        self.controller.step({"action": "Initialize", "gridSize": self.grid_size})

        # Grab first frame
        event = self.controller.step({"action": "Pass"})  # no-op to fetch frame
        self.current_frame = event.frame

        # Bookkeeping
        self.num_steps = 0

        # Ensure obs conforms to observation_space (resize if needed)
        obs = self._ensure_obs_shape(self.current_frame)
        return obs

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        assert self.controller is not None, "Environment must be reset before stepping."

        # Map discrete action to ProcTHOR/AI2-THOR action
        if action == 0:
            thor_action = {"action": "MoveAhead", "moveMagnitude": self.move_distance}
        elif action == 1:
            thor_action = {"action": "RotateLeft", "degrees": self.rotate_degrees}
        elif action == 2:
            thor_action = {"action": "RotateRight", "degrees": self.rotate_degrees}
        else:
            raise ValueError(f"Invalid action id {action}")

        event = self.controller.step(thor_action)
        self.current_frame = event.frame
        self.num_steps += 1

        # Simple shaping: small time penalty, success reward unused in template
        reward = -0.01
        done = self.num_steps >= self.max_steps
        info: Dict[str, Any] = {"lastActionSuccess": bool(event.metadata.get("lastActionSuccess", True))}

        obs = self._ensure_obs_shape(self.current_frame)
        return obs, float(reward), bool(done), info

    def render(self, mode: str = 'rgb_array') -> np.ndarray:
        if mode != 'rgb_array':
            raise NotImplementedError("Only rgb_array render mode is supported")
        if self.current_frame is None:
            # If not yet stepped, trigger a pass to get a frame
            if self.controller is None:
                return np.zeros(self.observation_space.shape, dtype=np.uint8)
            event = self.controller.step({"action": "Pass"})
            self.current_frame = event.frame
        return self._ensure_obs_shape(self.current_frame)

    def close(self) -> None:
        if self.controller is not None:
            try:
                self.controller.stop()
            except Exception:
                pass
            self.controller = None

    # Helpers
    def _ensure_obs_shape(self, frame: np.ndarray) -> np.ndarray:
        # If frame shape differs, center-crop/resize minimally to match declared observation space.
        # For template simplicity, if size differs, pad/crop using numpy.
        target_h, target_w, _ = self.observation_space.shape
        h, w, _ = frame.shape
        if (h, w) == (target_h, target_w):
            return frame
        # Simple center crop or pad
        out = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        # compute paste region
        paste_h = min(h, target_h)
        paste_w = min(w, target_w)
        h_off_src = (h - paste_h) // 2
        w_off_src = (w - paste_w) // 2
        h_off_dst = (target_h - paste_h) // 2
        w_off_dst = (target_w - paste_w) // 2
        out[h_off_dst:h_off_dst+paste_h, w_off_dst:w_off_dst+paste_w] = frame[h_off_src:h_off_src+paste_h, w_off_src:w_off_src+paste_w]
        return out 