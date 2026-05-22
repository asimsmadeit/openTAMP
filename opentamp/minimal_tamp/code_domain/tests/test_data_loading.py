"""SWE-bench loading and task-loader tests for the code domain."""

import json

import numpy as np

def test_mock_task_creation():
    """make_mock_task creates a valid SWEBenchTask."""
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    task = make_mock_task()
    assert task.instance_id == "mock__repo-001"
    assert task.repo == "mock/repo"
    assert task.user_request != ""
    assert len(task.fail_to_pass_tests) > 0
    assert len(task.pass_to_pass_tests) > 0
    assert task.gold_patch != ""


def test_task_from_dict():
    """_task_from_dict parses raw SWE-bench dict format."""
    from opentamp.minimal_tamp.code_domain.swebench_loader import _task_from_dict

    raw = {
        "instance_id": "test__repo-123",
        "repo": "test/repo",
        "base_commit": "deadbeef",
        "problem_statement": "Fix the bug",
        "FAIL_TO_PASS": '["test_a", "test_b"]',
        "PASS_TO_PASS": '["test_c"]',
        "patch": "diff content",
        "test_patch": "",
    }
    task = _task_from_dict(raw)
    assert task.instance_id == "test__repo-123"
    assert task.fail_to_pass_tests == ["test_a", "test_b"]
    assert task.pass_to_pass_tests == ["test_c"]
    assert task.user_request == "Fix the bug"


def test_parse_test_list_edge_cases():
    """_parse_test_list handles empty, malformed, and valid JSON."""
    from opentamp.minimal_tamp.code_domain.swebench_loader import _parse_test_list

    assert _parse_test_list("") == []
    assert _parse_test_list("[]") == []
    assert _parse_test_list('["a"]') == ["a"]
    assert _parse_test_list('["a", "b"]') == ["a", "b"]
    assert _parse_test_list("not json") == ["not json"]


def test_llm_backend_strips_markdown_fences_from_patch():
    """Repair output should be a raw diff even if the provider returns fences."""
    from opentamp.minimal_tamp.code_domain.llm_backend import _strip_markdown_fences

    fenced = "```diff\n--- a/foo.py\n+++ b/foo.py\n@@\n-old\n+new\n```"

    assert _strip_markdown_fences(fenced) == (
        "--- a/foo.py\n+++ b/foo.py\n@@\n-old\n+new"
    )


def test_llm_backend_repair_prompt_includes_failure_context():
    """Repair prompt should include failing test output and source snippets."""
    from opentamp.minimal_tamp.code_domain.llm_backend import LLMBackend

    class CapturingBackend(LLMBackend):
        def __init__(self):
            self.prompt = ""

        def _call_llm(self, prompt):
            self.prompt = prompt
            return "--- a/parser.py\n+++ b/parser.py\n@@\n-old\n+new\n"

    backend = CapturingBackend()
    context = {
        "target_tests": ["tests/test_parser.py::test_bug"],
        "validation_summary": {"contract_passed": False},
        "failing_tests": [{
            "test_name": "tests/test_parser.py::test_bug",
            "status": "failed",
            "pytest_name": "tests/test_parser.py::test_bug",
            "baseline": {
                "returncode": 1,
                "stdout": "AssertionError: expected 43 got 42",
                "stderr": "",
            },
            "post_patch": {},
        }],
        "test_snippets": [{
            "test_name": "tests/test_parser.py::test_bug",
            "path": "tests/test_parser.py",
            "snippet": "def test_bug():\n    assert parse() == 43\n",
        }],
    }

    backend.repair(
        user_request="fix parser",
        file_path="parser.py",
        file_content="def parse(): return 42\n",
        repair_context=context,
    )

    assert "AssertionError: expected 43 got 42" in backend.prompt
    assert "def test_bug" in backend.prompt
    assert "Use the failing test assertion" in backend.prompt


def test_load_from_local_json(tmp_path):
    """load_swebench_tasks loads from a local JSON file."""
    from opentamp.minimal_tamp.code_domain.swebench_loader import load_swebench_tasks

    data = [
        {
            "instance_id": "local__test-001",
            "repo": "local/test",
            "base_commit": "abc",
            "problem_statement": "Local test task",
            "FAIL_TO_PASS": '["test_x"]',
            "PASS_TO_PASS": '["test_y"]',
            "patch": "",
            "test_patch": "",
        }
    ]
    json_path = str(tmp_path / "tasks.json")
    with open(json_path, "w") as f:
        json.dump(data, f)

    tasks = load_swebench_tasks(dataset_name=json_path)
    assert len(tasks) == 1
    assert tasks[0].instance_id == "local__test-001"
    assert tasks[0].fail_to_pass_tests == ["test_x"]

    assert load_swebench_tasks(dataset_name=json_path, limit=0) == []


def test_load_hf_rows_via_api_parses_dataset_server_response(monkeypatch):
    """SWE-bench loader can fetch rows without HuggingFace datasets installed."""
    import io
    from opentamp.minimal_tamp.code_domain.swebench_loader import _load_hf_rows_via_api

    class _Response:
        def __enter__(self):
            return io.StringIO(json.dumps({
                "rows": [
                    {
                        "row_idx": 0,
                        "row": {
                            "instance_id": "repo__task-001",
                            "repo": "owner/repo",
                            "base_commit": "abc",
                            "problem_statement": "Fix it",
                            "FAIL_TO_PASS": '["test_a"]',
                            "PASS_TO_PASS": "[]",
                            "patch": "",
                            "test_patch": "",
                        },
                    }
                ],
                "num_rows_total": 1,
            }))

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda url, timeout=60: _Response(),
    )

    rows = _load_hf_rows_via_api("princeton-nlp/SWE-bench_Lite", limit=1)
    assert rows[0]["instance_id"] == "repo__task-001"
    assert rows[0]["FAIL_TO_PASS"] == '["test_a"]'


def _task_loader_config(dataset_name="", dataset_limit=None):
    from opentamp.minimal_tamp.core.config import TAMPConfig, EnvironmentConfig

    cfg = TAMPConfig()
    cfg.env = EnvironmentConfig(
        env_type="code",
        domain_file="opentamp/minimal_tamp/code_domain/code_meta.json",
        acts_file="opentamp/minimal_tamp/code_domain/code_acts.json",
        problem_file="opentamp/minimal_tamp/code_domain/code_prob.json",
        plan_logic_type="code",
        rollout_logic_type="code",
        plan_context_type="code",
        task_loader_type="code_swebench",
        dataset_name=dataset_name,
        dataset_split="test",
        dataset_limit=dataset_limit,
    )
    return cfg


def test_code_task_loader_loads_local_json(tmp_path):
    """CodeSWEBenchTaskLoader iterates local SWE-bench JSON deterministically."""
    from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader

    data = [
        {
            "instance_id": "local__test-001",
            "repo": "local/test",
            "base_commit": "abc",
            "problem_statement": "First task",
            "FAIL_TO_PASS": '["test_first"]',
            "PASS_TO_PASS": '["test_keep"]',
            "repo_path": str(tmp_path / "repo1"),
        },
        {
            "instance_id": "local__test-002",
            "repo": "local/test",
            "base_commit": "def",
            "problem_statement": "Second task",
            "FAIL_TO_PASS": '["test_second"]',
            "PASS_TO_PASS": "[]",
            "repo_path": str(tmp_path / "repo2"),
        },
    ]
    json_path = tmp_path / "tasks.json"
    json_path.write_text(json.dumps(data))

    loader = CodeSWEBenchTaskLoader(_task_loader_config(str(json_path), dataset_limit=1))
    tasks = list(loader.iter_tasks())

    assert [task.instance_id for task in tasks] == ["local__test-001"]
    assert tasks[0].user_request == "First task"
    assert tasks[0].repo_path == str(tmp_path / "repo1")


def test_code_task_loader_resets_env_and_builds_context(tmp_path):
    """Task loader is the single entry point for task -> env -> plan context."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task
    from opentamp.minimal_tamp.code_domain.plan_logic import get_plan_ctx
    from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader

    task = make_mock_task(
        instance_id="mock__repo-101",
        user_request="Fix parser edge case",
        fail_to_pass=["test_parser.py::test_edge"],
        pass_to_pass=["test_parser.py::test_existing"],
    )
    task.repo_path = str(tmp_path)

    env = CodeEnv()
    loader = CodeSWEBenchTaskLoader(_task_loader_config("mock", dataset_limit=1))
    obs, info = loader.reset_env_for_task(env, task)
    ctx = loader.build_plan_context(
        env,
        task,
        get_plan_ctx,
        trajectory=None,
        model_save_path="",
        acts=["localize", "repair", "validate"],
        config=loader.config,
        model_locks=None,
    )

    assert obs.shape == (72,)
    assert info["task_id"] == "mock__repo-101"
    assert env.user_request == "Fix parser edge case"
    assert env.test_results["test_parser.py::test_edge"] is False
    assert env.test_results["test_parser.py::test_existing"] is True
    assert ctx.env is env
    assert ctx.task is task
    assert ctx.repo_path == str(tmp_path)
    assert ctx.user_request == task.user_request
    assert ctx.attempt_state.get_filename("target_file") is None


def test_code_task_loader_uses_fresh_attempt_state_per_task(tmp_path):
    """Two task contexts cannot share sampler retry state."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task
    from opentamp.minimal_tamp.code_domain.plan_logic import get_plan_ctx
    from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader

    loader = CodeSWEBenchTaskLoader(_task_loader_config("mock", dataset_limit=2))
    env = CodeEnv()

    first = make_mock_task(instance_id="mock__repo-201", user_request="First")
    first.repo_path = str(tmp_path / "first")
    second = make_mock_task(instance_id="mock__repo-202", user_request="Second")
    second.repo_path = str(tmp_path / "second")

    loader.reset_env_for_task(env, first)
    first_ctx = loader.build_plan_context(env, first, get_plan_ctx)
    first_ctx.attempt_state.record_filename("target_file", "parser.py")

    loader.reset_env_for_task(env, second)
    second_ctx = loader.build_plan_context(env, second, get_plan_ctx)

    assert first_ctx.attempt_state is not second_ctx.attempt_state
    assert second_ctx.attempt_state.get_filename("target_file") is None
    assert second_ctx.task is second


def test_code_task_loader_can_reload_with_larger_limit():
    """A small first iteration must not permanently truncate the loader cache."""
    from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader

    loader = CodeSWEBenchTaskLoader(_task_loader_config("mock", dataset_limit=None))

    first = list(loader.iter_tasks(limit=1))
    second = list(loader.iter_tasks(limit=3))

    assert len(first) == 1
    assert len(second) == 3
    assert [task.instance_id for task in second] == [
        "mock__repo-001", "mock__repo-002", "mock__repo-003"
    ]


def test_code_task_loader_replaces_docker_runner_between_tasks(monkeypatch):
    """Real task changes must get a fresh Docker runner instead of reused setup."""
    from opentamp.minimal_tamp.code_domain import task_loader as task_loader_module
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import SWEBenchTask
    from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader

    class _DockerCfg:
        enabled = True

    class _Config:
        docker = _DockerCfg()

    created = []

    class FakeDockerRunner:
        def __init__(self, task, docker_config):
            self.task = task
            self.cfg = docker_config
            self.cleaned = False
            self.setup_count = 0
            self.repo_dir = f"/tmp/{task.instance_id}"
            created.append(self)

        def setup(self):
            self.setup_count += 1
            self.task.repo_path = self.repo_dir

        def cleanup(self):
            self.cleaned = True

    first = SWEBenchTask(
        instance_id="real__repo-001",
        repo="real/repo",
        base_commit="abc",
        user_request="first",
    )
    second = SWEBenchTask(
        instance_id="real__repo-002",
        repo="real/repo",
        base_commit="def",
        user_request="second",
    )
    env = CodeEnv()
    env.config = _Config()
    env.docker_runner = FakeDockerRunner(first, _DockerCfg())
    loader = CodeSWEBenchTaskLoader(_task_loader_config("mock"))

    monkeypatch.setattr(task_loader_module.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(
        "opentamp.minimal_tamp.code_domain.docker_runner.DockerRunner",
        FakeDockerRunner,
    )

    loader.reset_env_for_task(env, first)
    first_runner = env.docker_runner
    loader.reset_env_for_task(env, second)

    assert first_runner.cleaned is True
    assert env.docker_runner is not first_runner
    assert env.docker_runner.task is second
    assert env.docker_runner.setup_count == 1
    assert second.repo_path == "/tmp/real__repo-002"


def test_code_task_loader_requires_docker_for_real_tasks(monkeypatch):
    """Real SWE-bench execution should fail fast if Docker is enabled but missing."""
    import pytest
    from opentamp.minimal_tamp.code_domain import task_loader as task_loader_module
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import SWEBenchTask
    from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader

    class _DockerCfg:
        enabled = True

    class _Config:
        docker = _DockerCfg()

    task = SWEBenchTask(
        instance_id="real__repo-003",
        repo="real/repo",
        base_commit="abc",
        user_request="needs docker",
    )
    env = CodeEnv()
    env.config = _Config()
    loader = CodeSWEBenchTaskLoader(_task_loader_config("mock"))

    monkeypatch.setattr(task_loader_module.shutil, "which", lambda _: None)

    with pytest.raises(RuntimeError, match="Docker is enabled"):
        loader.reset_env_for_task(env, task)


def test_task_loader_registry_loads_default_and_code_loader():
    """Task loader registry keeps the generic hook out of domain-specific core paths."""
    from opentamp.minimal_tamp.core.task_loader import (
        NoOpTaskLoader,
        load_task_loader_class,
    )

    assert load_task_loader_class("none") is NoOpTaskLoader
    assert load_task_loader_class("code_swebench").__name__ == "CodeSWEBenchTaskLoader"
    assert (
        load_task_loader_class("opentamp.minimal_tamp.core.task_loader.NoOpTaskLoader")
        is NoOpTaskLoader
    )


def test_noop_task_loader_normalizes_legacy_reset_result():
    """Default loader should preserve envs whose reset returns only obs."""
    from opentamp.minimal_tamp.core.task_loader import NoOpTaskLoader

    class LegacyEnv:
        def reset(self):
            return np.array([1.0, 2.0])

    obs, info = NoOpTaskLoader().reset_env_for_task(LegacyEnv(), None)

    assert np.array_equal(obs, np.array([1.0, 2.0]))
    assert info == {}


# ===================================================================
# Step 2: CodeEnv
# ===================================================================
