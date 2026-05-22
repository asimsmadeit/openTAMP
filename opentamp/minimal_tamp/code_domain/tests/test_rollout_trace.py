"""Rollout-control encoding, artifact-store, and trace-event tests."""

import numpy as np

from opentamp.minimal_tamp.code_domain.tests.conftest import MockAction, MockParam, MockPlan

def test_controls_localize():
    """get_controls_from_action for localize produces search + select."""
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    logic = CodeCustomPlanLogic()
    plan = MockPlan("localize", user_request="Fix the bug")
    controls = logic.get_controls_from_action(plan, 0)

    assert len(controls) == 2
    assert controls[0]["op"] == "search_codebase"
    assert controls[0]["params"]["query"] == "Fix the bug"
    assert controls[1]["op"] == "select_file"
    assert controls[1]["params"]["file"] == "target_file"


def test_controls_repair():
    """get_controls_from_action for repair produces patch + apply + check."""
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    logic = CodeCustomPlanLogic()
    plan = MockPlan("repair")
    controls = logic.get_controls_from_action(plan, 0)

    assert len(controls) == 3
    assert controls[0]["op"] == "generate_patch"
    assert controls[1]["op"] == "apply_patch"
    assert controls[2]["op"] == "check_syntax"


def test_controls_use_sampled_file_and_patch_from_attempt_state():
    """Rollout controls should carry planner-sampled artifacts explicitly."""
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic,
        CodePlnCtx,
    )

    logic = CodeCustomPlanLogic()
    ctx = CodePlnCtx(user_request="Fix parser")
    ctx.attempt_state.record_filename("target_file", "parser.py")
    ctx.attempt_state.record_patch("patch0", "--- sampled patch ---")

    localize_plan = MockPlan("localize", user_request="Fix parser")
    localize_plan._pln_ctx = ctx
    localize_controls = logic.get_controls_from_action(localize_plan, 0)
    assert localize_controls[1]["params"]["file"] == "parser.py"

    repair_plan = MockPlan("repair")
    repair_plan._pln_ctx = ctx
    repair_plan.actions = [
        MockAction("repair", [MockParam("Patch", name="patch0")])
    ]
    repair_controls = logic.get_controls_from_action(repair_plan, 0)
    assert repair_controls[0]["params"]["file"] == "parser.py"
    assert repair_controls[0]["params"]["patch"] == "--- sampled patch ---"
    assert repair_controls[1]["params"]["patch"] == "--- sampled patch ---"


def test_controls_validate():
    """get_controls_from_action for validate produces test runs + evaluate."""
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    logic = CodeCustomPlanLogic()
    plan = MockPlan("validate", f2p=["test_a"], p2p=["test_b"])
    controls = logic.get_controls_from_action(plan, 0)

    assert len(controls) == 3
    assert controls[0]["op"] == "run_tests"
    assert controls[0]["params"]["tests"] == ["test_a"]
    assert controls[1]["op"] == "run_tests"
    assert controls[1]["params"]["tests"] == ["test_b"]
    assert controls[2]["op"] == "evaluate_intent"


# ===================================================================
# Step 4: Rollout logic
# ===================================================================

def test_rollout_logic_dimensions():
    """CodeCustomRolloutLogic reports correct dimensions."""
    from opentamp.minimal_tamp.code_domain.rollout_logic import CodeCustomRolloutLogic

    logic = CodeCustomRolloutLogic()
    assert logic.get_task_param_dim() == 128
    assert logic.get_task_object_onehot_size() == 3
    assert logic.get_task_change_dim() == 1


def test_rollout_auxiliary_info():
    """get_auxiliary_info returns correct shapes and types."""
    from opentamp.minimal_tamp.code_domain.rollout_logic import CodeCustomRolloutLogic
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    logic = CodeCustomRolloutLogic()
    pln_ctx = CodePlnCtx(user_request="Fix the bug")
    plan = MockPlan("localize", user_request="Fix the bug")

    controls = [{"op": "search_codebase"}, {"op": "select_file"}]
    params, objects = logic.get_auxiliary_info(plan, 0, controls, pln_ctx=pln_ctx)

    assert len(params) == 2
    assert params[0].shape == (128,)
    assert objects == [0, 0]  # localize = 0


def test_rollout_auxiliary_info_validate():
    """Validate action maps to type index 2."""
    from opentamp.minimal_tamp.code_domain.rollout_logic import CodeCustomRolloutLogic

    logic = CodeCustomRolloutLogic()
    plan = MockPlan("validate")
    controls = [{"op": "run_tests"}, {"op": "run_tests"}, {"op": "evaluate_intent"}]
    params, objects = logic.get_auxiliary_info(plan, 0, controls)

    assert len(params) == 3
    assert objects == [2, 2, 2]  # validate = 2


def test_rollout_postproc_obs():
    """postproc_obs concatenates observation and task param."""
    from opentamp.minimal_tamp.code_domain.rollout_logic import CodeCustomRolloutLogic

    logic = CodeCustomRolloutLogic()
    obs = np.zeros(72, dtype=np.float32)
    task_param = np.ones(128, dtype=np.float32)
    result = logic.postproc_obs(obs, task_param, "localize")
    assert result.shape == (200,)  # 72 + 128


def test_rollout_sample_pop_hook():
    """sample_pop_hook groups data by action type."""
    from opentamp.minimal_tamp.code_domain.rollout_logic import CodeCustomRolloutLogic

    logic = CodeCustomRolloutLogic()
    hist = {
        "obs_hist": [np.zeros(72), np.zeros(72), np.zeros(72)],
        "actions_hist": [{"op": "search"}, {"op": "select"}, {"op": "patch"}],
        "task_hist": [0, 0, 1],  # 2x localize, 1x repair
    }
    samples = {}
    logic.sample_pop_hook(None, None, 0, ["localize", "repair", "validate"], hist, samples)

    assert "localize" in samples
    assert "repair" in samples
    assert len(samples["localize"]) == 2
    assert len(samples["repair"]) == 1
    assert "hl" in samples
    assert len(samples["hl"]) == 3


def test_artifact_store_put_get_text_and_metadata(tmp_path):
    """ArtifactStore writes text payloads with inspectable metadata."""
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore

    store = ArtifactStore(
        root_dir=tmp_path,
        run_id="run1",
        default_metadata={"task_id": "task-1"},
    )

    artifact_id = store.put_text(
        "prompt",
        "localize this bug",
        metadata={"action_name": "localize"},
    )

    assert store.get(artifact_id) == "localize this bug"
    metadata = store.get_metadata(artifact_id)
    assert metadata["artifact_id"] == artifact_id
    assert metadata["kind"] == "prompt"
    assert metadata["task_id"] == "task-1"
    assert metadata["action_name"] == "localize"


def test_jsonl_writer_roundtrip(tmp_path):
    """Structured events are written as JSONL without numeric mmap buffers."""
    from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter

    writer = JSONLWriter(tmp_path / "events.jsonl")
    writer.write({"task_id": "task-1", "obs": np.array([1.0, 2.0])})
    writer.write({"task_id": "task-2", "success": np.bool_(True)})

    events = writer.read_all()
    assert events == [
        {"task_id": "task-1", "obs": [1.0, 2.0]},
        {"task_id": "task-2", "success": True},
    ]


def test_code_sample_encoder_records_action_events(tmp_path):
    """CodeSampleEncoder emits trainable labels plus artifact references."""
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx
    from opentamp.minimal_tamp.code_domain.sample_encoder import CodeSampleEncoder

    store = ArtifactStore(root_dir=tmp_path, run_id="run1")
    prompt_id = store.put_text("localize_prompt", "prompt")
    response_id = store.put_json("localize_response", [{"file": "parser.py"}])
    patch_id = store.put_text("repair_patch", "--- patch ---")

    ctx = CodePlnCtx(
        user_request="Fix parser",
        code_state={
            "files": {},
            "diff": "--- patch ---",
            "compiles": False,
            "compile_observed": True,
            "ready_to_validate": True,
            "test_output": "{'test_parser': False}",
            "compile_output_artifact_id": "compile-output-1",
            "test_output_artifact_id": "test-output-1",
            "test_execution_output_artifact_id": "test-execution-1",
        },
        test_results={"test_parser": False},
        fail_to_pass_tests=["test_parser"],
    )
    ctx.task = type("Task", (), {"instance_id": "task-1"})()
    ctx.artifact_store = store
    ctx.attempt_state.record_filename("target_file", "parser.py")
    ctx.attempt_state.record_patch("patch0", "--- patch ---", artifact_id=patch_id)
    ctx.attempt_state.record_artifact("localize_prompt", prompt_id)
    ctx.attempt_state.record_artifact("localize_response", response_id)

    encoder = CodeSampleEncoder(artifact_store=store)
    localize_event = encoder.encode_event(
        "localize",
        ctx,
        observation=np.zeros(72, dtype=np.float32),
        outcome={"success": True},
    )
    repair_event = encoder.encode_event(
        "repair",
        ctx,
        observation=np.ones(72, dtype=np.float32),
        outcome={"compiles": False},
    )
    validate_event = encoder.encode_event(
        "validate",
        ctx,
        outcome={"all_tests_pass": False},
    )

    assert localize_event["selected_file"] == "parser.py"
    assert localize_event["prompt_artifact_id"] == prompt_id
    assert localize_event["response_artifact_id"] == response_id
    assert localize_event["obs"][0] == 0.0
    assert repair_event["patch_artifact_id"] == patch_id
    assert repair_event["compile_output_artifact_id"] == "compile-output-1"
    assert repair_event["patch_label"] == "--- patch ---"
    assert repair_event["outcome"]["compiles"] is False
    assert validate_event["test_results"] == {"test_parser": False}
    assert validate_event["test_output_artifact_id"] == "test-output-1"
    assert validate_event["test_execution_output_artifact_id"] == "test-execution-1"
    assert validate_event["outcome"]["all_tests_pass"] is False


def test_code_env_records_execution_output_artifacts(tmp_path):
    """CodeEnv stores real compile/test command output as referenced artifacts."""
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    class FakeDockerRunner:
        def __init__(self):
            self.last_compile_result = None
            self.last_test_results = {}

        def setup(self):
            return None

        def cleanup(self):
            return None

        def apply_patch(self, patch):
            self.last_compile_result = {
                "command": "python -m py_compile /workspace/parser.py",
                "returncode": 1,
                "stdout": "",
                "stderr": "SyntaxError: invalid syntax",
                "timed_out": False,
            }
            return False

        def run_tests(self, test_names):
            self.last_test_results = {
                test_names[0]: {
                    "test_name": test_names[0],
                    "pytest_name": "tests/test_parser.py::test_bug",
                    "command": "python -m pytest tests/test_parser.py::test_bug",
                    "returncode": 1,
                    "stdout": "FAILED tests/test_parser.py::test_bug",
                    "stderr": "",
                    "timed_out": False,
                    "passed": False,
                }
            }
            return {test_names[0]: False}

    env = CodeEnv(docker_runner=FakeDockerRunner())
    env.artifact_store = ArtifactStore(root_dir=tmp_path, run_id="execution")
    task = make_mock_task(
        instance_id="task-1",
        fail_to_pass=["tests/test_parser.py::test_bug"],
        pass_to_pass=[],
    )
    env.reset(options={"task": task})

    _, _, _, _, repair_info = env.step({
        "action_name": "repair",
        "params": {"patch": "--- a/parser.py\n+++ b/parser.py\n@@\n-bug\n+fix\n"},
    })
    compile_artifact_id = repair_info["compile_output_artifact_id"]
    compile_output = env.artifact_store.get(compile_artifact_id)
    assert compile_output["returncode"] == 1
    assert "SyntaxError" in compile_output["stderr"]
    assert env.code_state["compile_output_artifact_id"] == compile_artifact_id

    _, _, _, _, validate_info = env.step({
        "action_name": "validate",
        "params": {"tests": ["tests/test_parser.py::test_bug"]},
    })
    test_artifact_id = validate_info["test_execution_output_artifact_id"]
    test_output = env.artifact_store.get(test_artifact_id)
    assert test_output["tests/test_parser.py::test_bug"]["returncode"] == 1
    assert "FAILED" in test_output["tests/test_parser.py::test_bug"]["stdout"]
    assert env.code_state["test_execution_output_artifact_id"] == test_artifact_id


def test_validation_ignores_unresolved_pass_to_pass_labels(tmp_path):
    """Non-executable pass-to-pass labels are reported, not counted as regressions."""
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.code_predicates import AllTestsPass
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    class FakeDockerRunner:
        def __init__(self):
            self.calls = 0
            self.last_test_results = {}

        def setup(self):
            return None

        def cleanup(self):
            return None

        def run_tests(self, test_names):
            self.calls += 1
            baseline = self.calls == 1
            values = {}
            self.last_test_results = {}
            for test_name in test_names:
                if test_name == "test_bug":
                    passed = False if baseline else True
                    executable = True
                    returncode = 1 if baseline else 0
                    pytest_name = "tests/test_bug.py::test_bug"
                elif test_name == "test_existing":
                    passed = True
                    executable = True
                    returncode = 0
                    pytest_name = "tests/test_existing.py::test_existing"
                else:
                    passed = False
                    executable = False
                    returncode = 4
                    pytest_name = None
                values[test_name] = passed
                self.last_test_results[test_name] = {
                    "test_name": test_name,
                    "pytest_name": pytest_name,
                    "command": "test command",
                    "returncode": returncode,
                    "stdout": "",
                    "stderr": "" if executable else "Could not convert",
                    "timed_out": False,
                    "executable": executable,
                    "passed": passed,
                }
            return values

    task = make_mock_task(
        instance_id="task-1",
        fail_to_pass=["test_bug"],
        pass_to_pass=["test_existing", "human-readable description"],
    )
    env = CodeEnv(docker_runner=FakeDockerRunner())
    env.artifact_store = ArtifactStore(root_dir=tmp_path, run_id="validation")
    env.reset(options={"task": task})
    _, reward, done, _, info = env.step({
        "action_name": "validate",
        "params": {"tests": task.fail_to_pass_tests + task.pass_to_pass_tests},
    })

    summary = info["validation_summary"]
    assert summary["contract_passed"] is True
    assert summary["ignored_unresolved_count"] == 1
    assert summary["status_counts"]["unresolved"] == 1
    assert env.test_results["human-readable description"] is False
    assert env.is_success() is True
    assert reward == 1.0
    assert done is True

    pred = AllTestsPass(
        name="all_tests",
        params=[MockParam("CodeRepo", name="code_repo")],
        expected_param_types=["CodeRepo"],
        env=env,
    )
    assert pred.test(0) is True


def test_validation_fails_real_pass_to_pass_regression():
    """A baseline-passing pass-to-pass test that fails after repair is a regression."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    class FakeDockerRunner:
        def __init__(self):
            self.calls = 0
            self.last_test_results = {}

        def setup(self):
            return None

        def cleanup(self):
            return None

        def run_tests(self, test_names):
            self.calls += 1
            baseline = self.calls == 1
            values = {}
            self.last_test_results = {}
            for test_name in test_names:
                if test_name == "test_bug":
                    passed = False if baseline else True
                else:
                    passed = True if baseline else False
                values[test_name] = passed
                self.last_test_results[test_name] = {
                    "test_name": test_name,
                    "pytest_name": f"tests/{test_name}.py::{test_name}",
                    "command": "test command",
                    "returncode": 0 if passed else 1,
                    "stdout": "",
                    "stderr": "",
                    "timed_out": False,
                    "executable": True,
                    "passed": passed,
                }
            return values

    task = make_mock_task(
        instance_id="task-1",
        fail_to_pass=["test_bug"],
        pass_to_pass=["test_existing"],
    )
    env = CodeEnv(docker_runner=FakeDockerRunner())
    env.reset(options={"task": task})
    _, reward, done, _, info = env.step({
        "action_name": "validate",
        "params": {"tests": task.fail_to_pass_tests + task.pass_to_pass_tests},
    })

    summary = info["validation_summary"]
    assert summary["contract_passed"] is False
    assert summary["pass_to_pass_regressions"] == 1
    assert info["validation_results"]["test_existing"]["status"] == "regression"
    assert env.is_success() is False
    assert reward == 0.0
    assert done is False


def test_env_step_writes_structured_trace_event(tmp_path):
    """Planner-level env_step can append JSONL trace events for distillation."""
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic, CodePlnCtx

    ctx = CodePlnCtx(user_request="Fix parser")
    ctx.task = type("Task", (), {"instance_id": "task-1"})()
    ctx.artifact_store = ArtifactStore(root_dir=tmp_path, run_id="run1")
    ctx.trace_writer = JSONLWriter(tmp_path / "events.jsonl")
    ctx.attempt_state.record_filename("target_file", "parser.py")

    action = MockAction(
        "localize",
        params=[MockParam("CodeRepo", "code_repo"), MockParam("File", "target_file")],
    )
    plan = MockPlan("localize")
    plan.actions = [action]

    CodeCustomPlanLogic().env_step(ctx, plan, 0)

    events = ctx.trace_writer.read_all()
    assert len(events) == 1
    assert events[0]["task_id"] == "task-1"
    assert events[0]["action_name"] == "localize"
    assert events[0]["selected_file"] == "parser.py"


def test_code_control_actions_encode_before_numeric_mmap_append():
    """Code-domain dict controls must be encoded before numeric mmap storage."""
    from opentamp.minimal_tamp.rollout import _create_mmap_hist_dict, _close_mmap_hist_dict
    from opentamp.minimal_tamp.code_domain.rollout_logic import CodeCustomRolloutLogic

    logic = CodeCustomRolloutLogic()
    encoded = logic.encode_control_action(
        {"op": "select_file", "params": {"file": "parser.py"}}
    )
    hist = _create_mmap_hist_dict(max_rows=2)
    try:
        hist["actions_hist"].append(encoded)
        assert len(hist["actions_hist"]) == 1
        assert np.asarray(hist["actions_hist"][0]).shape == (4,)
    finally:
        _close_mmap_hist_dict(hist)
