"""Trace collection, manifest, checker, and evaluation-manifest tests."""

import json

def test_collect_code_data_mock_run_writes_manifest_events_and_artifacts(tmp_path):
    """Collection script produces inspectable JSONL traces for a mock task."""
    from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import collect_code_data

    out_dir = tmp_path / "code_data"
    manifest = collect_code_data(
        dataset="mock",
        split="test",
        limit=1,
        out=str(out_dir),
        force=True,
        runner="direct",
        mock_llm=True,
        no_docker=True,
    )

    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "events.jsonl").exists()
    assert (out_dir / "episodes.jsonl").exists()
    assert manifest["tasks_total"] == 1
    assert manifest["tasks_solved"] == 1
    assert manifest["episodes_path"].endswith("episodes.jsonl")
    assert manifest["predictions_path"].endswith("predictions.jsonl")
    assert manifest["predictions"]["num_predictions"] == 1
    assert (out_dir / "predictions.jsonl").exists()
    events = JSONLWriter(out_dir / "events.jsonl").read_all()
    assert [event["action_name"] for event in events] == [
        "localize", "repair", "validate"
    ]
    assert events[0]["selected_file"] == "utils.py"
    assert events[1]["patch_artifact_id"]
    episodes = JSONLWriter(out_dir / "episodes.jsonl").read_all()
    assert len(episodes) == 1
    assert episodes[0]["status"] == "solved"
    assert episodes[0]["num_events"] == 3
    assert list((out_dir / "artifacts").rglob("*.txt"))


def test_direct_sequence_retries_repair_with_post_patch_failure_context(tmp_path, monkeypatch):
    """Direct collection should retry repair after validation adds new evidence."""
    from types import SimpleNamespace
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic,
        CodePlnCtx,
        IntentBelief,
        IntentHypothesis,
    )
    from opentamp.minimal_tamp.code_domain.scripts import collect_code_data as collect_mod

    test_name = "tests/test_parser.py::test_bug"
    patch_a = (
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def parse():\n"
        "-    return 42\n"
        "+    return 'bad'\n"
    )
    patch_b = (
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def parse():\n"
        "-    return 42\n"
        "+    return 43\n"
    )

    class RecordingBackend:
        def __init__(self):
            self.calls = []
            self.patches = [patch_a, patch_b]

        def repair(self, **kwargs):
            self.calls.append(kwargs)
            return self.patches.pop(0)

    class Param:
        attrs = ("name", "_type", "value")
        value = None

        def __init__(self, name, param_type):
            self.name = name
            self._type = param_type

        def get_type(self):
            return self._type

        def is_symbol(self):
            return True

    class Action:
        active_timesteps = (0, 2)

        def __init__(self, name, params):
            self.name = name
            self.params = [Param(pname, ptype) for pname, ptype in params]

    class Plan:
        def __init__(self):
            self.actions = [
                Action("localize", [("code_repo", "CodeRepo"), ("target_file", "File")]),
                Action("repair", [
                    ("code_repo", "CodeRepo"),
                    ("target_file", "File"),
                    ("patch0", "Patch"),
                ]),
                Action("validate", [("code_repo", "CodeRepo")]),
            ]
            self.params = {}
            self.domain = None

    class RetryPlanLogic(CodeCustomPlanLogic):
        def __init__(self, env):
            super().__init__()
            self.env = env
            self.validate_calls = 0

        def env_step(self, pln_ctx, plan, idx):
            action_name = plan.actions[idx].name
            if action_name == "repair":
                pln_ctx.code_state["compile_observed"] = True
                pln_ctx.code_state["compiles"] = True
                return pln_ctx
            if action_name == "validate":
                self.validate_calls += 1
                if self.validate_calls == 1:
                    pln_ctx.code_state["validation_results"] = {
                        test_name: {
                            "counts_for_success": True,
                            "passed": False,
                            "status": "failed",
                            "pytest_name": test_name,
                        }
                    }
                    pln_ctx.code_state["validation_summary"] = {
                        "contract_passed": False
                    }
                    pln_ctx.code_state["test_execution_output"] = {
                        test_name: {
                            "pytest_name": test_name,
                            "returncode": 1,
                            "stdout": "post-patch assertion still failed",
                            "stderr": "",
                            "passed": False,
                            "executable": True,
                        }
                    }
                    self.env.success = False
                else:
                    pln_ctx.code_state["validation_results"][test_name]["passed"] = True
                    pln_ctx.code_state["validation_results"][test_name]["status"] = "passed"
                    pln_ctx.code_state["validation_summary"] = {
                        "contract_passed": True
                    }
                    self.env.success = True
            return pln_ctx

    def fake_localize(plan, idx, pln_ctx, param_group):
        pln_ctx.attempt_state.record_filename("target_file", "parser.py")
        return {"target_file": {}}

    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "parser.py").write_text("def parse():\n    return 42\n")
    (repo / "tests" / "test_parser.py").write_text(
        "def test_bug():\n    assert parse() == 43\n"
    )

    backend = RecordingBackend()
    ctx = CodePlnCtx(
        user_request="fix parser",
        fail_to_pass_tests=[test_name],
        code_state={
            "baseline_test_execution_output": {
                test_name: {
                    "pytest_name": test_name,
                    "returncode": 1,
                    "stdout": "baseline assertion failed",
                    "stderr": "",
                    "passed": False,
                    "executable": True,
                }
            },
            "test_execution_output": {},
            "validation_results": {},
            "validation_summary": None,
        },
        belief=IntentBelief([
            IntentHypothesis("fix parser", [], "fix_logic", confidence=1.0)
        ]),
    )
    ctx.repo_path = str(repo)
    ctx._llm_backend = backend
    env = SimpleNamespace(success=False, is_success=lambda: env.success)
    plan = Plan()

    monkeypatch.setattr(collect_mod, "read_plan_from_files", lambda *args: {})
    monkeypatch.setattr(code_samplers, "localize_sampler", fake_localize)

    solved = collect_mod._run_direct_sequence(
        SimpleNamespace(env=SimpleNamespace(
            domain_file="domain", acts_file="acts", problem_file="prob"
        )),
        SimpleNamespace(plan=lambda ot_objs, label=None: plan),
        RetryPlanLogic(env),
        env,
        ctx,
    )

    assert solved is True
    assert len(backend.calls) == 2
    second_context = backend.calls[1]["repair_context"]
    record = second_context["failing_tests"][0]
    assert record["baseline"]["stdout"] == "baseline assertion failed"
    assert record["post_patch"]["stdout"] == "post-patch assertion still failed"
    assert patch_a in ctx.attempt_state.previous_patches
    assert "Previous patch attempts: 1" in backend.calls[1]["user_request"]


def test_collect_code_data_filters_by_task_id_file(tmp_path):
    """Collection can run the same loaded split on an explicit task-id subset."""
    from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import collect_code_data

    task_ids_path = tmp_path / "task_ids.txt"
    task_ids_path.write_text("mock__repo-002\n")
    out_dir = tmp_path / "filtered_code_data"

    manifest = collect_code_data(
        dataset="mock",
        split="test",
        limit=3,
        out=str(out_dir),
        force=True,
        runner="direct",
        mock_llm=True,
        no_docker=True,
        task_ids=str(task_ids_path),
    )
    events = JSONLWriter(out_dir / "events.jsonl").read_all()

    assert manifest["tasks_total"] == 1
    assert manifest["task_ids"] == ["mock__repo-002"]
    assert {event["task_id"] for event in events} == {"mock__repo-002"}


def test_collect_code_data_records_and_applies_ablation_flags(tmp_path):
    """Collection flags disable belief and record judge/observation ablations."""
    from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import collect_code_data

    out_dir = tmp_path / "ablation_code_data"
    manifest = collect_code_data(
        dataset="mock",
        split="test",
        limit=1,
        out=str(out_dir),
        force=True,
        runner="direct",
        mock_llm=True,
        no_docker=True,
        belief_off=True,
        judge_off=True,
        observation_only=True,
    )
    events = JSONLWriter(out_dir / "events.jsonl").read_all()

    assert manifest["ablation"] == {
        "belief_off": True,
        "judge_off": True,
        "observation_only": True,
    }
    assert events[0]["belief"]["num_hypotheses"] == 0
    assert events[0]["belief"]["certain"] is False


def test_summarize_code_data_reports_counts(tmp_path):
    """Summary script reports task, event, and artifact counts."""
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import collect_code_data
    from opentamp.minimal_tamp.code_domain.scripts.summarize_code_data import summarize_run

    out_dir = tmp_path / "code_data"
    collect_code_data(
        dataset="mock",
        split="test",
        limit=1,
        out=str(out_dir),
        force=True,
        runner="direct",
        mock_llm=True,
        no_docker=True,
    )

    summary = summarize_run(out_dir)
    assert summary["tasks_total"] == 1
    assert summary["tasks_solved"] == 1
    assert summary["events_by_action"] == {
        "localize": 1,
        "repair": 1,
        "validate": 1,
    }
    assert summary["episodes"] == 1
    assert summary["episodes_by_status"] == {"solved": 1}
    assert summary["artifact_count"] > 0


def test_build_code_eval_manifest_compares_same_heldout_set(tmp_path):
    """Final eval manifest reports planner and policy metrics on same tasks."""
    from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter
    from opentamp.minimal_tamp.code_domain.scripts.build_code_eval_manifest import (
        build_code_eval_manifest,
    )

    planner_dir = tmp_path / "planner"
    policy_dir = tmp_path / "policy"
    for run_dir, runner, solved in [
        (planner_dir, "direct", 1),
        (policy_dir, "policy", 0),
    ]:
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text(json.dumps({
            "runner": runner,
            "inference_mode": "llm" if runner == "direct" else "distilled_policy",
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": "2026-01-01T00:00:10Z",
            "tasks_total": 1,
            "tasks_solved": solved,
            "tasks_failed": 1 - solved,
            "failures": [] if solved else [{"stage": "validate"}],
        }))
        JSONLWriter(run_dir / "episodes.jsonl").write({
            "task_id": "task-heldout",
            "status": "solved" if solved else "failed",
        })
        JSONLWriter(run_dir / "events.jsonl").write({
            "task_id": "task-heldout",
            "action_name": "repair",
            "patch_label": "--- a/a.py\n+++ b/a.py\n@@\n-old\n+new\n",
        })
        JSONLWriter(run_dir / "events.jsonl").write({
            "task_id": "task-heldout",
            "action_name": "validate",
            "api_cost_estimate": 0.25,
            "fail_to_pass_tests": ["test_bug"],
            "pass_to_pass_tests": ["test_existing"],
            "test_results": {
                "test_bug": bool(solved),
                "test_existing": True,
            },
        })

    ablation_dir = tmp_path / "eval" / "ablations" / "belief_off"
    ablation_dir.mkdir(parents=True)
    (ablation_dir / "manifest.json").write_text(json.dumps({
        "runner": "direct",
        "inference_mode": "llm",
        "ablation": {"belief_off": True},
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": "2026-01-01T00:00:05Z",
        "tasks_total": 1,
        "tasks_solved": 1,
        "tasks_failed": 0,
        "failures": [],
    }))
    JSONLWriter(ablation_dir / "episodes.jsonl").write({
        "task_id": "task-heldout",
        "status": "solved",
    })
    JSONLWriter(ablation_dir / "events.jsonl").write({
        "task_id": "task-heldout",
        "action_name": "validate",
        "test_results": {"test_bug": True},
        "fail_to_pass_tests": ["test_bug"],
    })

    out_path = tmp_path / "eval" / "manifest.json"
    manifest = build_code_eval_manifest(
        planner_dir,
        policy_dir,
        out_path,
        ablation_root=tmp_path / "eval" / "ablations",
        official_harness=True,
        official_dry_run=True,
    )

    assert out_path.exists()
    assert manifest["same_heldout_set"] is True
    assert manifest["heldout_task_ids"] == ["task-heldout"]
    assert manifest["planner_direct"]["success_rate"] == 1.0
    assert manifest["policy_direct"]["success_rate"] == 0.0
    assert manifest["policy_direct"]["fail_to_pass_remaining_failures"] == 1
    assert manifest["policy_direct"]["failures_by_stage"] == {"validate": 1}
    assert manifest["ablations"]["belief_off"]["ablation"] == {"belief_off": True}
    assert manifest["official_harness"]["planner_direct"]["returncode"] is None
    assert "--predictions_path" in manifest["official_harness"]["planner_direct"]["cmd"]
    assert (
        manifest["official_harness"]["planner_direct"]["predictions_path"]
        == str(planner_dir / "predictions.jsonl")
    )


def test_check_code_data_validates_artifact_refs(tmp_path):
    """Trace checker catches schema and artifact-reference regressions."""
    from opentamp.minimal_tamp.code_domain.scripts.check_code_data import check_code_data
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import collect_code_data

    out_dir = tmp_path / "code_data"
    collect_code_data(
        dataset="mock",
        split="test",
        limit=1,
        out=str(out_dir),
        force=True,
        runner="direct",
        mock_llm=True,
        no_docker=True,
    )

    report = check_code_data(out_dir)
    assert report["ok"] is True
    assert report["errors"] == []
    assert report["events_by_action"] == {
        "localize": 1,
        "repair": 1,
        "validate": 1,
    }
    assert report["episodes"] == 1
    assert report["episodes_by_status"] == {"solved": 1}
    assert report["artifact_refs"] > 0


def test_collect_code_data_classifies_compile_failure():
    """Unsolved runs should distinguish compile failure from test failure."""
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import (
        _unsolved_failure,
    )

    env = type("Env", (), {
        "code_state": {"compile_observed": True, "compiles": False},
        "test_results": {"test_a": False},
    })()
    failure = _unsolved_failure("task-1", env)
    assert failure == {
        "task_id": "task-1",
        "stage": "repair",
        "reason": "patch did not compile",
    }


def test_collect_code_data_preserves_explicit_failure_stage():
    """Failure stages come from collection control flow, not message matching."""
    from opentamp.minimal_tamp.code_domain.scripts.collect_code_data import (
        _failure_from_exception,
    )

    failure = _failure_from_exception(
        "task-1",
        "repair",
        RuntimeError("docker validate test patch noise"),
    )
    assert failure["stage"] == "repair"
    assert failure["reason"].startswith("RuntimeError:")
