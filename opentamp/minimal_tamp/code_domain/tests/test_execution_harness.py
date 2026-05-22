"""Patch validation, DockerRunner, and official harness wrapper tests."""

import json

from opentamp.minimal_tamp.code_domain.tests.conftest import _build_fake_action

def test_docker_runner_apply_patch_checks_syntax(tmp_path, monkeypatch):
    """Applying a diff is not enough; DockerRunner must verify syntax."""
    from types import SimpleNamespace
    from opentamp.minimal_tamp.code_domain.docker_runner import DockerRunner

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "foo.py").write_text("x = 1\n")

    runner = DockerRunner(SimpleNamespace(instance_id="mock__repo-001"))
    runner.repo_dir = str(repo)
    runner._setup_done = True
    monkeypatch.setattr(runner, "check_syntax", lambda: False)

    patch = (
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@\n"
        "-x = 1\n"
        "+def broken(:\n"
    )

    assert runner.apply_patch(patch) is False
    assert "def broken" in (repo / "foo.py").read_text()


def test_patch_validation_rejects_malformed_hunk_lines():
    """Malformed diffs should be rejected before Docker or official grading."""
    from opentamp.minimal_tamp.code_domain.patch_utils import validate_repair_patch

    patch = (
        "--- a/foo.py\n"
        "+++ b/foo.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def ok():\n"
        "bad context without a diff prefix\n"
        "+    return 1\n"
    )

    result = validate_repair_patch(patch)

    assert result.valid is False
    assert result.stage == "syntax"
    assert "malformed hunk line" in result.reason


def test_repair_sampler_rejects_invalid_patch_and_records_retry_context(tmp_path):
    """Invalid repair diffs should become retry memory, not exported patches."""
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    plan = _build_fake_action("repair", [
        ("code_repo", "CodeRepo"), ("target_file", "File"), ("patch0", "Patch")
    ])

    class BadPatchBackend:
        def repair(self, **kwargs):
            return (
                "--- a/parser.py\n"
                "+++ b/parser.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def parse():\n"
                "missing-prefix line\n"
                "+    return 43\n"
            )

    (tmp_path / "parser.py").write_text("def parse():\n    return 42\n")
    ctx = CodePlnCtx(user_request="fix parser")
    ctx.repo_path = str(tmp_path)
    ctx._llm_backend = BadPatchBackend()
    ctx.artifact_store = ArtifactStore(root_dir=tmp_path, run_id="bad-patch")
    ctx.attempt_state.record_filename("target_file", "parser.py")

    result = code_samplers.repair_sampler(plan, 0, ctx, None)

    assert result is None
    assert code_samplers.get_sampled_patch("patch0", ctx) is None
    assert ctx.attempt_state.patch_failures
    assert ctx.attempt_state.patch_failures[0]["stage"] == "syntax"
    artifact_id = ctx.attempt_state.get_artifact("patch_validation_failure")
    assert artifact_id is not None
    assert "missing-prefix" in ctx.attempt_state.previous_patches[0]


def test_code_env_records_cumulative_repo_diff_for_repair_events(tmp_path):
    """Official predictions should use cumulative repo diff after retries."""
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    class FakeDockerRunner:
        def __init__(self):
            self.last_compile_result = {
                "command": "python -m py_compile /workspace/parser.py",
                "returncode": 0,
                "stdout": "",
                "stderr": "",
                "timed_out": False,
            }

        def setup(self):
            return None

        def cleanup(self):
            return None

        def apply_patch(self, patch):
            return True

        def run_tests(self, test_names):
            return {test_name: True for test_name in test_names}

        def current_diff(self):
            return "--- a/parser.py\n+++ b/parser.py\n@@\n-42\n+43\n"

    env = CodeEnv(docker_runner=FakeDockerRunner())
    env.artifact_store = ArtifactStore(root_dir=tmp_path, run_id="repo-diff")
    env.reset(options={"task": make_mock_task(fail_to_pass=[], pass_to_pass=[])})

    _, _, _, _, info = env.step({
        "action_name": "repair",
        "params": {"patch": "--- a/parser.py\n+++ b/parser.py\n@@\n-42\n+bad\n"},
    })

    assert env.code_state["repo_diff"].endswith("+43\n")
    assert info["repo_diff_artifact_id"] == env.code_state["repo_diff_artifact_id"]
    assert env.artifact_store.get(info["repo_diff_artifact_id"]).endswith("+43\n")


def test_docker_runner_uses_django_test_runner(tmp_path, monkeypatch):
    """Django tasks should execute through tests/runtests.py, not pytest."""
    import subprocess
    from types import SimpleNamespace
    from opentamp.minimal_tamp.code_domain.docker_runner import DockerRunner

    repo = tmp_path / "repo"
    (repo / "django").mkdir(parents=True)
    (repo / "django" / "__init__.py").write_text("")
    (repo / "tests").mkdir()
    (repo / "tests" / "runtests.py").write_text("")

    runner = DockerRunner(SimpleNamespace(instance_id="django__django-10914"))
    runner.repo_dir = str(repo)
    runner._setup_done = True
    commands = []

    def fake_exec(cmd, timeout=None):
        commands.append(cmd)
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="ok", stderr=""
        )

    monkeypatch.setattr(runner, "_exec", fake_exec)
    result = runner.run_tests([
        "test_override_file_upload_permissions (test_utils.tests.OverrideSettingsTests)"
    ])

    assert result == {
        "test_override_file_upload_permissions (test_utils.tests.OverrideSettingsTests)": True
    }
    assert "python tests/runtests.py" in commands[0]
    assert "test_utils.tests.OverrideSettingsTests.test_override_file_upload_permissions" in commands[0]
    assert "python -m pytest" not in commands[0]


def test_docker_runner_records_unresolved_django_test_labels(tmp_path):
    """Non-test descriptions are recorded as harness failures, not passes."""
    from types import SimpleNamespace
    from opentamp.minimal_tamp.code_domain.docker_runner import DockerRunner

    repo = tmp_path / "repo"
    (repo / "django").mkdir(parents=True)
    (repo / "django" / "__init__.py").write_text("")
    (repo / "tests").mkdir()
    (repo / "tests" / "runtests.py").write_text("")

    runner = DockerRunner(SimpleNamespace(instance_id="django__django-10914"))
    runner.repo_dir = str(repo)
    runner._setup_done = True
    result = runner.run_tests(["assertRaisesMessage shouldn't interpret RE special chars."])

    assert result == {"assertRaisesMessage shouldn't interpret RE special chars.": False}
    record = runner.last_test_results["assertRaisesMessage shouldn't interpret RE special chars."]
    assert record["returncode"] == 4
    assert "Could not convert" in record["stderr"]


def test_export_swebench_predictions_uses_latest_repair_patch(tmp_path):
    """Official SWE-bench grading consumes one final patch per task."""
    from opentamp.minimal_tamp.code_domain.scripts.export_swebench_predictions import (
        export_swebench_predictions,
    )

    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()
    events = [
        {"task_id": "repo__task-1", "action_name": "localize"},
        {
            "task_id": "repo__task-1",
            "action_name": "repair",
            "patch_label": "--- a/a.py\n+++ b/a.py\n@@\n-old\n+first\n",
        },
        {
            "task_id": "repo__task-1",
            "action_name": "repair",
            "patch_label": "--- a/a.py\n+++ b/a.py\n@@\n-old\n+final\n",
            "repo_diff_label": "--- a/a.py\n+++ b/a.py\n@@\n-old\n+cumulative\n",
        },
    ]
    (trace_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n"
    )

    out = tmp_path / "predictions.jsonl"
    summary = export_swebench_predictions(trace_dir, out, model_name="test-model")

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert summary["num_predictions"] == 1
    assert rows == [{
        "instance_id": "repo__task-1",
        "model_name_or_path": "test-model",
        "model_patch": "--- a/a.py\n+++ b/a.py\n@@\n-old\n+cumulative\n",
    }]


def test_run_swebench_harness_eval_builds_official_command(tmp_path):
    """Harness evaluation should delegate environment setup to SWE-bench."""
    from opentamp.minimal_tamp.code_domain.scripts.run_swebench_harness_eval import (
        run_swebench_harness_eval,
    )

    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps({
            "instance_id": "repo__task-1",
            "model_name_or_path": "test-model",
            "model_patch": "",
        }) + "\n"
    )

    result = run_swebench_harness_eval(
        predictions=predictions,
        run_id="dry-run",
        instance_ids=["repo__task-1"],
        dry_run=True,
    )

    cmd = result["cmd"]
    assert "swebench.harness.run_evaluation" in cmd
    assert "--predictions_path" in cmd
    assert str(predictions) in cmd
    assert "--instance_ids" in cmd
    assert "repo__task-1" in cmd


def test_collect_code_data_detects_invalid_local_validation_environment():
    """Baseline-only validation failures should not drive repair retries."""
    from types import SimpleNamespace
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import (
        _local_validation_environment_invalid,
        _unsolved_failure,
    )

    pln_ctx = SimpleNamespace(code_state={
        "validation_summary": {
            "contract_passed": False,
            "ignored_baseline_failed_count": 2,
            "status_counts": {"baseline_failed": 2, "unresolved": 1},
        }
    })

    assert _local_validation_environment_invalid(pln_ctx) is True
    failure = _unsolved_failure("repo__task-1", pln_ctx)
    assert failure["stage"] == "validate"
    assert "pass-to-pass baseline tests failed" in failure["reason"]


def test_collect_code_data_retries_when_required_failure_is_actionable():
    """Baseline warnings should not block retries with real fail-to-pass output."""
    from types import SimpleNamespace
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import (
        _local_validation_environment_invalid,
    )

    pln_ctx = SimpleNamespace(code_state={
        "validation_summary": {
            "contract_passed": False,
            "ignored_baseline_failed_count": 1,
            "status_counts": {"baseline_failed": 1, "failed": 1},
        }
    })

    assert _local_validation_environment_invalid(pln_ctx) is False
    assert pln_ctx.code_state["validation_environment_warning"] is True
    assert "actionable failure output" in (
        pln_ctx.code_state["validation_environment_warning_reason"]
    )
