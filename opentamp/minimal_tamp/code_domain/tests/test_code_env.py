"""CodeEnv reset, step, state-vector, and mock-execution tests."""

import numpy as np

def test_env_reset_and_step():
    """CodeEnv resets and accepts step operations."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv

    env = CodeEnv()
    obs, info = env.reset()
    assert obs.shape == (72,)  # 20 + 1 + 50 + 1
    assert np.all(obs == 0.0)

    obs, r, done, trunc, info = env.step({"op": "select_file", "params": {"file": "utils.py"}})
    assert env.code_state["files"]["utils.py"]["exists"] is True
    assert obs[0] == 1.0  # first file slot
    assert r == 0.0
    assert done is False


def test_env_with_mock_task():
    """CodeEnv initializes from a mock SWEBenchTask."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    task = make_mock_task()
    env = CodeEnv(task=task)
    obs, info = env.reset()

    assert info["task_id"] == "mock__repo-001"
    assert env.user_request == task.user_request
    assert len(env.fail_to_pass_tests) == 1
    assert len(env.pass_to_pass_tests) == 1
    # fail_to_pass starts False, pass_to_pass starts True
    assert env.test_results[task.fail_to_pass_tests[0]] is False
    assert env.test_results[task.pass_to_pass_tests[0]] is True


def test_env_mock_operations():
    """Mock mode operations return synthetic success data."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    task = make_mock_task()
    env = CodeEnv(task=task)
    env.reset()

    # Search
    _, _, _, _, info = env.step({"op": "search_codebase", "params": {"query": "bug"}})
    assert len(info["search_results"]) > 0

    # Select file
    env.step({"op": "select_file", "params": {"file": "target.py"}})
    assert "target.py" in env.code_state["files"]

    # Generate patch
    _, _, _, _, info = env.step({"op": "generate_patch", "params": {"file": "target.py"}})
    assert info["patch"] != ""

    # Apply patch (mock always succeeds)
    _, _, _, _, info = env.step({"op": "apply_patch", "params": {}})
    assert info["compiles"] is True
    assert env.code_state["compiles"] is True


def test_env_mock_test_execution():
    """Mock test execution flips fail_to_pass tests to True."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    task = make_mock_task()
    env = CodeEnv(task=task)
    env.reset()

    # Run tests — mock flips fail_to_pass to True
    all_tests = task.fail_to_pass_tests + task.pass_to_pass_tests
    obs, reward, done, trunc, info = env.step({"op": "run_tests", "params": {"tests": all_tests}})

    assert all(info["test_results"].get(t, False) for t in all_tests)
    assert reward == 1.0
    assert done is True


def test_env_state_vector():
    """State vector encodes file, compile, test, and belief flags correctly."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task
    from opentamp.minimal_tamp.code_domain.plan_logic import IntentBelief, IntentHypothesis

    task = make_mock_task()
    env = CodeEnv(task=task)
    env.reset()

    # File slot
    env.step({"op": "select_file", "params": {"file": "a.py"}})
    assert env.get_state()[0] == 1.0

    # Compile slot (index 20)
    env.step({"op": "apply_patch", "params": {}})
    assert env.get_state()[20] == 1.0

    # Belief certainty slot (index 71)
    env.belief = IntentBelief([IntentHypothesis("fix", ["a.py"], "fix_logic", 1.0)])
    env._update_state_vector()
    assert env.get_state()[71] == 1.0


def test_env_render():
    """Render returns a 64x64x3 image."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv

    env = CodeEnv()
    env.reset()
    img = env.render()
    assert img.shape == (64, 64, 3)


def test_env_truncation():
    """Env truncates after 30 steps."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv

    env = CodeEnv()
    env.reset()
    for _ in range(30):
        obs, r, done, trunc, info = env.step({"op": "select_file", "params": {"file": "x.py"}})
    assert trunc is True
