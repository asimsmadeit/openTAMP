import gymnasium as gym
from gymnasium import Env

try:
    from nle import nethack
    from nle.env import tasks
except ImportError as e:
    raise ImportError(
        "NetHackEnv requires the `nle` package. Install it with `pip install nle`."
    ) from e

# Mapping of NetHack item class symbols to descriptive names.
ITEM_CLASSES = {
    ')': 'weapon',
    '[': 'armor',
    '%': 'comestible',
    '?': 'scroll',
    '+': 'spellbook',
    '!': 'potion',
    '=': 'ring',
    '"': 'amulet',
    '/': 'wand',
    '(': 'tool',
    '*': 'gem',
    '`': 'boulder_or_statue',
    '0': 'iron_ball',
    '_': 'chain',
    '.': 'venom'
}

class NetHackEnv(Env):
    """Wrapper environment around NLE for use in OpenTAMP."""

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 60}

    def __init__(self, env_id: str = "NetHackScore-v0", **kwargs):
        """Create a NetHack environment.

        Parameters
        ----------
        env_id: str
            The NLE gym id to construct, e.g., ``"NetHackScore-v0"``.
        **kwargs:
            Additional arguments passed to ``gym.make``.
        """
        self.env = gym.make(env_id, **kwargs)
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

    def step(self, action):
        return self.env.step(action)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def render(self, mode="human"):
        return self.env.render(mode=mode)

    def close(self):
        self.env.close()

    def get_symbolic_inventory(self, obs):
        """Return a symbolic inventory representation.

        Parameters
        ----------
        obs: dict
            Observation returned by NLE containing inventory fields.

        Returns
        -------
        list of tuples
            ``[(letter, class_name), ...]`` for each item in inventory.
        """
        letters = obs.get("inv_letters", [])
        classes = obs.get("inv_oclasses", [])
        return [
            (chr(l), ITEM_CLASSES.get(chr(c), "unknown"))
            for l, c in zip(letters, classes)
        ]

