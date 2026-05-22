"""Sampler entrypoint, retry-memory, and belief-to-prompt tests."""

import os

from opentamp.minimal_tamp.code_domain.tests.conftest import _build_fake_action

def test_localize_sampler_stashes_filename():
    """localize_sampler calls LLM and writes filename to attempt state."""
    import tempfile
    from unittest.mock import MagicMock
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    plan = _build_fake_action("localize", [("code_repo", "CodeRepo"),
                                            ("target_file", "File")])

    backend = MagicMock()
    backend.localize.return_value = [
        {"file": "src/parser.py", "confidence": 0.9, "reason": "relevant"},
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        os.makedirs(os.path.join(tmpdir, "src"))
        with open(os.path.join(tmpdir, "src", "parser.py"), "w") as f:
            f.write("def parse_math(value):\n    return value\n")
        ctx = CodePlnCtx(user_request="fix parse_math")
        ctx.repo_path = tmpdir
        ctx._llm_backend = backend

        result = code_samplers.localize_sampler(plan, 0, ctx, None)

    assert result is not None, "sampler should succeed with valid candidates"
    assert code_samplers.get_sampled_filename("target_file", ctx) == "src/parser.py"
    call = backend.localize.call_args.kwargs
    assert call["localization_context"]
    assert call["test_names"] == []


def test_localization_context_prefers_implementation_files(tmp_path):
    """Repository scan should surface implementation files before test files."""
    from opentamp.minimal_tamp.code_domain import code_samplers

    (tmp_path / "django" / "conf").mkdir(parents=True)
    (tmp_path / "django" / "core" / "files").mkdir(parents=True)
    (tmp_path / "tests" / "auth_tests").mkdir(parents=True)
    (tmp_path / "django" / "conf" / "global_settings.py").write_text(
        "FILE_UPLOAD_PERMISSIONS = None\nFILE_UPLOAD_DIRECTORY_PERMISSIONS = None\n"
    )
    (tmp_path / "django" / "core" / "files" / "storage.py").write_text(
        "class FileSystemStorage:\n"
        "    def __init__(self, file_permissions_mode=None):\n"
        "        self.file_permissions_mode = file_permissions_mode\n"
    )
    (tmp_path / "tests" / "auth_tests" / "test_handlers.py").write_text(
        "def test_password_handler():\n    pass\n"
    )

    context = code_samplers._build_localization_context(
        str(tmp_path),
        "Set default FILE_UPLOAD_PERMISSION to 0o644 for uploaded files.",
        test_names=["test_override_file_upload_permissions (test_utils.tests.OverrideSettingsTests)"],
    )
    paths = [item["file"] for item in context[:3]]

    assert "django/conf/global_settings.py" in paths
    assert "django/core/files/storage.py" in paths
    assert "tests/auth_tests/test_handlers.py" not in paths


def test_localization_uses_fail_to_pass_not_full_regression_suite():
    """Localization context should not be dominated by pass-to-pass labels."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    ctx = CodePlnCtx(
        user_request="fix upload permissions",
        fail_to_pass_tests=["test_override_file_upload_permissions"],
        pass_to_pass_tests=["test_all", "test_simple_equal", "test_database_queries"],
    )

    assert code_samplers._localization_test_names(ctx) == [
        "test_override_file_upload_permissions"
    ]


def test_merge_localization_candidates_boosts_repo_signal(tmp_path):
    """Strong repository matches can outrank weak LLM test-file candidates."""
    from opentamp.minimal_tamp.code_domain import code_samplers

    (tmp_path / "django" / "conf").mkdir(parents=True)
    (tmp_path / "tests" / "auth_tests").mkdir(parents=True)
    (tmp_path / "django" / "conf" / "global_settings.py").write_text(
        "FILE_UPLOAD_PERMISSIONS = None\n"
    )
    (tmp_path / "tests" / "auth_tests" / "test_handlers.py").write_text("pass\n")

    merged = code_samplers._merge_localization_candidates(
        [{"file": "tests/auth_tests/test_handlers.py", "confidence": 0.95}],
        [{
            "file": "django/conf/global_settings.py",
            "score": 20.0,
            "reason": "matched terms: file, upload, permissions",
        }],
        str(tmp_path),
    )

    assert merged[0]["file"] == "django/conf/global_settings.py"


def test_repair_sampler_generates_patch_after_localize():
    """repair_sampler reads localize output, produces patch, stashes it."""
    import tempfile
    from unittest.mock import MagicMock
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    plan = _build_fake_action("repair", [("code_repo", "CodeRepo"),
                                          ("target_file", "File"),
                                          ("patch0", "Patch")])

    backend = MagicMock()
    backend.repair.return_value = (
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1 +1 @@\n"
        "-def buggy(): return 42\n"
        "+def buggy(): return 'fix'\n"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "parser.py"), "w") as f:
            f.write("def buggy(): return 42\n")

        ctx = CodePlnCtx(user_request="fix")
        ctx.repo_path = tmpdir
        ctx._llm_backend = backend
        ctx.attempt_state.record_filename("target_file", "parser.py")

        result = code_samplers.repair_sampler(plan, 0, ctx, None)

    assert result is not None, "repair should succeed"
    patch = code_samplers.get_sampled_patch("patch0", ctx)
    assert patch is not None and "return 'fix'" in patch


def test_repair_sampler_passes_failure_output_and_test_source(tmp_path):
    """repair_sampler gives repair backends concrete failing-test evidence."""
    from unittest.mock import MagicMock
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    plan = _build_fake_action("repair", [
        ("code_repo", "CodeRepo"), ("target_file", "File"), ("patch0", "Patch")
    ])
    backend = MagicMock()
    backend.repair.return_value = (
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def parse():\n"
        "-    return 42\n"
        "+    return 43\n"
    )

    repo_path = tmp_path / "repo"
    (repo_path / "tests" / "test_utils").mkdir(parents=True)
    (repo_path / "parser.py").write_text("def parse():\n    return 42\n")
    (repo_path / "tests" / "test_utils" / "tests.py").write_text(
        "class ParserTests:\n"
        "    def test_bug(self):\n"
        "        assert parse() == 43\n"
    )

    test_name = "test_bug (test_utils.tests.ParserTests)"
    ctx = CodePlnCtx(
        user_request="fix parser",
        fail_to_pass_tests=[test_name],
        code_state={
            "baseline_test_execution_output": {
                test_name: {
                    "pytest_name": "test_utils/tests.py::ParserTests::test_bug",
                    "returncode": 1,
                    "stdout": "AssertionError: assert 42 == 43",
                    "stderr": "",
                    "passed": False,
                    "executable": True,
                }
            },
            "test_execution_output": {},
            "validation_results": {},
            "validation_summary": None,
        },
    )
    ctx.repo_path = str(repo_path)
    ctx._llm_backend = backend
    ctx.artifact_store = ArtifactStore(root_dir=tmp_path, run_id="repair-context")
    ctx.attempt_state.record_filename("target_file", "parser.py")

    result = code_samplers.repair_sampler(plan, 0, ctx, None)

    assert result is not None
    repair_context = backend.repair.call_args.kwargs["repair_context"]
    assert repair_context["failing_tests"][0]["baseline"]["stdout"] == (
        "AssertionError: assert 42 == 43"
    )
    assert repair_context["test_snippets"][0]["path"] == "tests/test_utils/tests.py"
    assert "def test_bug" in repair_context["test_snippets"][0]["snippet"]
    prompt_id = ctx.attempt_state.get_artifact("repair_prompt")
    prompt = ctx.artifact_store.get(prompt_id)
    assert "AssertionError: assert 42 == 43" in prompt
    assert "def test_bug" in prompt


def test_repair_context_includes_related_identifier_assignments(tmp_path):
    """Exact setting/constant definitions should be visible to repair."""
    from opentamp.minimal_tamp.code_domain import code_samplers

    (tmp_path / "django" / "conf").mkdir(parents=True)
    (tmp_path / "django" / "core" / "files").mkdir(parents=True)
    (tmp_path / "django" / "conf" / "global_settings.py").write_text(
        "FILE_UPLOAD_PERMISSIONS = None\n"
    )
    (tmp_path / "django" / "core" / "files" / "storage.py").write_text(
        "from django.conf import settings\n"
        "def mode():\n"
        "    return settings.FILE_UPLOAD_PERMISSIONS\n"
    )

    snippets = code_samplers._related_identifier_snippets(
        str(tmp_path),
        "AssertionError: None != 420\nFILE_UPLOAD_PERMISSIONS should be 0o644",
        selected_file="django/core/files/storage.py",
    )

    assert snippets[0]["file"] == "django/conf/global_settings.py"
    assert snippets[0]["assignment_match"] is True
    assert "FILE_UPLOAD_PERMISSIONS = None" in snippets[0]["snippet"]


def test_read_file_from_repo_tolerates_non_utf8_source(tmp_path):
    """Repo scans should skip bad bytes instead of failing localization."""
    from opentamp.minimal_tamp.code_domain import code_samplers

    source = tmp_path / "bad_encoding.py"
    source.write_bytes(b"def ok():\n    return b'\\xb7'\n# bad byte: \xb7\n")

    content = code_samplers._read_file_from_repo(str(tmp_path), "bad_encoding.py")

    assert "def ok" in content
    assert "bad byte" in content


def test_repair_sampler_failure_analysis_can_switch_target_file(tmp_path):
    """Failure reflection can move repair to a better non-test source file."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    plan = _build_fake_action("repair", [
        ("code_repo", "CodeRepo"), ("target_file", "File"), ("patch0", "Patch")
    ])

    class ReflectingBackend:
        def __init__(self):
            self.analysis_calls = []
            self.repair_calls = []

        def analyze_failure(self, **kwargs):
            self.analysis_calls.append(kwargs)
            return {
                "summary": "The default is defined in settings.",
                "mistake": "The previous patch changed the reader, not the default.",
                "next_action": "switch_file",
                "target_file": "django/conf/global_settings.py",
                "instructions": "Change FILE_UPLOAD_PERMISSIONS from None to 0o644.",
            }

        def repair(self, **kwargs):
            self.repair_calls.append(kwargs)
            return (
                "--- a/django/conf/global_settings.py\n"
                "+++ b/django/conf/global_settings.py\n"
                "@@ -1 +1 @@\n"
                "-FILE_UPLOAD_PERMISSIONS = None\n"
                "+FILE_UPLOAD_PERMISSIONS = 0o644\n"
            )

    repo_path = tmp_path / "repo"
    (repo_path / "django" / "conf").mkdir(parents=True)
    (repo_path / "django" / "core" / "files").mkdir(parents=True)
    (repo_path / "tests").mkdir()
    (repo_path / "django" / "conf" / "global_settings.py").write_text(
        "FILE_UPLOAD_PERMISSIONS = None\n"
    )
    (repo_path / "django" / "core" / "files" / "storage.py").write_text(
        "from django.conf import settings\n"
        "def mode(): return settings.FILE_UPLOAD_PERMISSIONS\n"
    )
    (repo_path / "tests" / "test_storage.py").write_text(
        "def test_upload_permissions():\n"
        "    assert default_storage.file_permissions_mode == 0o644\n"
    )

    test_name = "tests/test_storage.py::test_upload_permissions"
    backend = ReflectingBackend()
    ctx = CodePlnCtx(
        user_request="Set default FILE_UPLOAD_PERMISSIONS to 0o644",
        fail_to_pass_tests=[test_name],
        code_state={
            "baseline_test_execution_output": {
                test_name: {
                    "pytest_name": test_name,
                    "returncode": 1,
                    "stdout": "AssertionError: None != 420",
                    "stderr": "",
                    "passed": False,
                    "executable": True,
                }
            },
            "test_execution_output": {
                test_name: {
                    "pytest_name": test_name,
                    "returncode": 1,
                    "stdout": "AssertionError: None != 420",
                    "stderr": "",
                    "passed": False,
                    "executable": True,
                }
            },
            "validation_results": {
                test_name: {
                    "counts_for_success": True,
                    "passed": False,
                    "status": "failed",
                    "pytest_name": test_name,
                }
            },
            "validation_summary": {"contract_passed": False},
        },
    )
    ctx.repo_path = str(repo_path)
    ctx._llm_backend = backend
    ctx.attempt_state.record_filename("target_file", "django/core/files/storage.py")
    ctx.attempt_state.previous_patches.append(
        "--- a/django/core/files/storage.py\n+++ b/django/core/files/storage.py\n"
    )

    result = code_samplers.repair_sampler(plan, 0, ctx, None)

    assert result is not None
    assert backend.analysis_calls
    assert backend.repair_calls[0]["file_path"] == "django/conf/global_settings.py"
    assert code_samplers.get_sampled_filename(
        "target_file", ctx
    ) == "django/conf/global_settings.py"
    assert "FILE_UPLOAD_PERMISSIONS = 0o644" in code_samplers.get_sampled_patch(
        "patch0", ctx
    )


def test_repair_test_snippet_starts_near_target_method():
    """Long nearby tests should not push the target assertion out of context."""
    from opentamp.minimal_tamp.code_domain import code_samplers

    content = (
        "class OverrideSettingsTests:\n"
        "    def test_previous(self):\n"
        + "\n".join(f"        self.assertEqual({i}, {i})" for i in range(80))
        + "\n"
        "    def test_override_file_upload_permissions(self):\n"
        "        self.assertEqual(default_storage.file_permissions_mode, 0o644)\n"
        "        with self.settings(FILE_UPLOAD_PERMISSIONS=0o777):\n"
        "            self.assertEqual(default_storage.file_permissions_mode, 0o777)\n"
    )

    snippet = code_samplers._snippet_for_symbol(
        content, "test_override_file_upload_permissions", max_chars=600
    )

    assert "def test_override_file_upload_permissions" in snippet
    assert "FILE_UPLOAD_PERMISSIONS=0o777" in snippet
    assert "self.assertEqual(default_storage.file_permissions_mode, 0o777)" in snippet


def test_samplers_record_prompt_response_and_patch_artifacts(tmp_path):
    """Samplers keep text artifacts out of numeric rollout buffers."""
    from unittest.mock import MagicMock
    from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    localize_plan = _build_fake_action("localize", [
        ("code_repo", "CodeRepo"), ("target_file", "File")
    ])
    repair_plan = _build_fake_action("repair", [
        ("code_repo", "CodeRepo"), ("target_file", "File"), ("patch0", "Patch")
    ])
    backend = MagicMock()
    backend.localize.return_value = [
        {"file": "parser.py", "confidence": 0.9, "reason": "relevant"},
    ]
    backend.repair.return_value = (
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1 +1 @@\n"
        "-def buggy(): return 42\n"
        "+def buggy(): return 'fix'\n"
    )

    repo_path = tmp_path / "repo"
    repo_path.mkdir()
    (repo_path / "parser.py").write_text("def buggy(): return 42\n")

    ctx = CodePlnCtx(user_request="fix parser")
    ctx.task = type("Task", (), {"instance_id": "task-1"})()
    ctx.repo_path = str(repo_path)
    ctx._llm_backend = backend
    ctx.artifact_store = ArtifactStore(root_dir=tmp_path, run_id="artifacts")

    assert code_samplers.localize_sampler(localize_plan, 0, ctx, None) is not None
    assert code_samplers.repair_sampler(repair_plan, 0, ctx, None) is not None

    prompt_id = ctx.attempt_state.get_artifact("localize_prompt")
    response_id = ctx.attempt_state.get_artifact("localize_response")
    patch_id = ctx.attempt_state.get_artifact("repair_patch")
    assert "fix parser" in ctx.artifact_store.get(prompt_id)
    assert ctx.artifact_store.get(response_id)[0]["file"] == "parser.py"
    assert "return 'fix'" in ctx.artifact_store.get(patch_id)
    assert ctx.artifact_store.get_metadata(patch_id)["task_id"] == "task-1"


def test_sampler_failure_returns_none():
    """All three samplers return None on the documented failure paths."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    ctx = CodePlnCtx(user_request="test")  # no repo_path

    plan = _build_fake_action("localize", [("target_file", "File")])
    assert code_samplers.localize_sampler(plan, 0, ctx, None) is None

    plan = _build_fake_action("repair", [("target_file", "File"),
                                          ("patch0", "Patch")])
    assert code_samplers.repair_sampler(plan, 0, ctx, None) is None


def test_modify_preds_from_failure_clears_sampler_cache():
    """On repair/validate failure, attempt state is cleared so next run
    triggers a fresh LLM call instead of reusing stale selections."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic, CodePlnCtx,
        IntentBelief, IntentHypothesis,
    )

    belief = IntentBelief([
        IntentHypothesis("a", ["a.py"], "s1", 0.7),
        IntentHypothesis("b", ["b.py"], "s2", 0.3),
    ])
    ctx = CodePlnCtx(user_request="fix", belief=belief)
    ctx.attempt_state.record_patch("patch0", "old patch")
    ctx.attempt_state.record_filename("target_file", "wrong.py")

    logic = CodeCustomPlanLogic()

    class _A:
        name = "repair"
    class _P:
        actions = [_A()]
        params = {}
        domain = None

    fail_info = []
    logic.modify_preds_from_failure(fail_info, ctx, _P(), 0)

    assert code_samplers.get_sampled_patch("patch0", ctx) is None, \
        "repair failure must clear current patch"


def test_belief_shift_changes_sampler_prompt():
    """LLM-as-judge loop: judge score -> belief shift -> next sampler call
    sees a prompt biased by the updated top hypothesis. Before this wiring
    (belief -> prompt), retries produced identical LLM inputs and thus
    identical outputs — defeating the backtracking machinery."""
    import tempfile
    from pathlib import Path
    from unittest.mock import MagicMock
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodePlnCtx, IntentBelief, IntentHypothesis,
    )

    belief = IntentBelief([
        IntentHypothesis("Use split() to tokenize", ["parser.py"],
                         "split_based", confidence=0.7),
        IntentHypothesis("Use regex to parse", ["parser.py"],
                         "regex_based", confidence=0.3),
    ])
    ctx = CodePlnCtx(user_request="Fix parse_math")
    ctx.belief = belief

    backend = MagicMock()
    backend.repair.return_value = "--- patch1 ---"

    plan = _build_fake_action("repair", [
        ("code_repo", "CodeRepo"), ("target_file", "File"), ("patch0", "Patch"),
    ])

    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "parser.py").write_text("x = 1\n")
        ctx.repo_path = tmpdir
        ctx._llm_backend = backend
        ctx.attempt_state.record_filename("target_file", "parser.py")

        code_samplers.repair_sampler(plan, 0, ctx, None)
        prompt_1 = backend.repair.call_args.kwargs["user_request"]

        # Simulate judge rejection, belief shift
        belief.update_from_llm_feedback(score=0.2, reason="split fails")
        ctx.attempt_state.clear_patches()
        backend.repair.return_value = "--- patch2 ---"

        code_samplers.repair_sampler(plan, 0, ctx, None)
        prompt_2 = backend.repair.call_args.kwargs["user_request"]

    assert prompt_1 != prompt_2, "judge -> belief -> prompt loop is broken"
    assert "split_based" in prompt_1
    assert "regex_based" in prompt_2
    assert "Previous patch attempts" in prompt_2


def test_env_step_observes_when_env_attached():
    """env_step executes via env when pln_ctx.env is set; reads real outcomes."""
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic, CodePlnCtx,
    )
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    env = CodeEnv()
    env.reset(options={"task": make_mock_task()})

    ctx = CodePlnCtx(user_request="fix")
    ctx.env = env
    ctx.attempt_state.record_filename("target_file", "src/x.py")

    plan = _build_fake_action("localize", [("target_file", "File")])

    logic = CodeCustomPlanLogic()
    logic.env_step(ctx, plan, 0)

    # env should have been stepped; code_state should mirror env's real state
    assert "src/x.py" in ctx.code_state["files"]
    assert ctx.code_state["files"]["src/x.py"]["exists"] is True
