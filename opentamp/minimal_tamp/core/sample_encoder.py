"""Structured sample encoding utilities."""

import json
from pathlib import Path

import numpy as np


def to_jsonable(value):
    """Convert common numeric containers into JSON-serializable values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, set):
        return [to_jsonable(v) for v in sorted(value)]
    return value


class JSONLWriter:
    """Append structured events to a JSONL file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event):
        with self.path.open("a") as f:
            f.write(json.dumps(to_jsonable(event), sort_keys=True) + "\n")

    def read_all(self):
        if not self.path.exists():
            return []
        events = []
        with self.path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
        return events

    def __deepcopy__(self, memo):
        return self


class SampleEncoder:
    """Base class for domains that emit structured training events."""

    def encode_event(self, *args, **kwargs):
        raise NotImplementedError

    def finalize_episode(self, episode_events):
        return {"events": to_jsonable(episode_events)}
