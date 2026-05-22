"""Shared test helpers for the code-domain suite."""

import os
import sys

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class MockParam:
    """Mock plan parameter with type."""

    def __init__(self, ptype, name="unnamed"):
        self._type = ptype
        self.name = name

    def get_type(self):
        return self._type


class MockAction:
    """Mock plan action."""

    def __init__(self, name, params=None):
        self.name = name
        self.params = params or []


class MockPlan:
    """Mock plan for testing get_controls_from_action."""

    def __init__(self, action_name, user_request="", f2p=None, p2p=None):
        self.actions = [MockAction(action_name)]
        self.params = {
            "code_repo": MockParam("CodeRepo"),
            "target_file": MockParam("File"),
        }
        pln_ctx = type("Ctx", (), {
            "user_request": user_request,
            "fail_to_pass_tests": f2p or [],
            "pass_to_pass_tests": p2p or [],
        })()
        self._pln_ctx = pln_ctx


def _build_fake_action(name, params):
    """Build a minimal action compatible with the samplers' expectations."""

    class _P:
        def __init__(self, n, t):
            self.name = n
            self._type = t
            self.attrs = ("name", "_type", "value")
            self.value = None

        def get_type(self):
            return self._type

        def is_symbol(self):
            return True

    class _A:
        def __init__(self):
            self.name = name
            self.params = [_P(n, t) for n, t in params]
            self.active_timesteps = (0, 2)

    class _Plan:
        def __init__(self, action):
            self.actions = [action]

    a = _A()
    return _Plan(a)
