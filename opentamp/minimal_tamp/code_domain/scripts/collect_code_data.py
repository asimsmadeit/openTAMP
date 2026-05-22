"""Collect structured code-domain planner traces."""

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from opentamp.minimal_tamp.backtrack_plan_recursive import read_plan_from_files
from opentamp.minimal_tamp.code_domain.attempt_state import CodeAttemptState
from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
from opentamp.minimal_tamp.code_domain.domain_config import CodeDomainConfig
from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic
from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader
from opentamp.minimal_tamp.core.artifact_store import ArtifactStore
from opentamp.minimal_tamp.core.planner_strategy import load_planner_strategy_from_config
from opentamp.minimal_tamp.core.sample_encoder import JSONLWriter
from opentamp.minimal_tamp.experiments.code_plan_suite import get_suite
from opentamp.minimal_tamp.rollout import produce_plan


DIRECT_REPAIR_VALIDATE_ATTEMPTS = 3


def collect_code_data(dataset, split="test", limit=1, out="experiment_logs/code_data/smoke_001",
                      config_path=None, force=False, runner="direct",
                      mock_llm=False, no_docker=False, policy_model=None,
                      task_ids=None, exclude_task_ids=None,
                      belief_off=False, judge_off=False,
                      observation_only=False, export_predictions=True,
                      predictions_out=None):
    """Run code-domain collection and return the manifest dict."""
    if runner == "policy" and not policy_model:
        raise ValueError("runner='policy' requires policy_model")
    if mock_llm and policy_model:
        raise ValueError("mock_llm and policy_model are mutually exclusive")
    out_dir = Path(out)
    _prepare_out_dir(out_dir, force=force)
    run_id = out_dir.name
    started_at = _now_iso()

    cfg = _build_tamp_config(dataset, split, limit)
    domain_cfg = CodeDomainConfig.load(config_path)
    if no_docker:
        domain_cfg.docker.enabled = False

    artifact_store = ArtifactStore(root_dir=out_dir / "artifacts", run_id=run_id)
    trace_writer = JSONLWriter(out_dir / "events.jsonl")
    episode_writer = JSONLWriter(out_dir / "episodes.jsonl")
    failures = []
    tasks_solved = 0
    tasks_total = 0
    task_id_filter = _task_id_set(task_ids)
    task_id_exclusions = _task_id_set(exclude_task_ids) or set()
    ablation = {
        "belief_off": bool(belief_off),
        "judge_off": bool(judge_off),
        "observation_only": bool(observation_only),
    }

    with open(cfg.env.acts_file) as f:
        acts = list(json.load(f).keys())

    env = CodeEnv(config=domain_cfg)
    env.artifact_store = artifact_store
    policy_backend = _load_policy_backend(policy_model) if policy_model else None
    task_loader = CodeSWEBenchTaskLoader(cfg)
    plan_logic = CodeCustomPlanLogic()
    planner_strategy = load_planner_strategy_from_config(cfg)

    try:
        for task in task_loader.iter_tasks(limit=limit):
            task_id = getattr(task, "instance_id", "unknown")
            if task_id_filter is not None and task_id not in task_id_filter:
                continue
            if task_id in task_id_exclusions:
                continue
            tasks_total += 1
            attempt_id = f"{task_id}:{tasks_total - 1}"
            episode_started_at = _now_iso()
            event_start_idx = len(trace_writer.read_all())
            failure = None
            solved = False
            problem_spec_artifact_id = None
            stage = "setup"
            try:
                stage = "docker_setup" if domain_cfg.docker.enabled else "env_reset"
                obs, _ = task_loader.reset_env_for_task(env, task)
                if policy_backend is not None:
                    env.llm_backend = policy_backend
                elif mock_llm:
                    env.llm_backend = DeterministicMockLLMBackend()
                stage = "plan_context"
                pln_ctx = task_loader.build_plan_context(
                    env,
                    task,
                    plan_logic.get_plan_ctx,
                    trajectory=None,
                    model_save_path=str(out_dir / "weights"),
                    acts=acts,
                    config=cfg,
                    model_locks=None,
                )
                _apply_ablation_flags(pln_ctx, env, ablation)
                pln_ctx.artifact_store = artifact_store
                pln_ctx.trace_writer = trace_writer
                pln_ctx.attempt_state = CodeAttemptState()
                pln_ctx.attempt_id = attempt_id
                problem_spec_artifact_id = _store_populated_problem_spec(
                    cfg.env.problem_file,
                    plan_logic,
                    pln_ctx,
                    artifact_store,
                    task_id,
                    attempt_id,
                )
                if policy_backend is not None:
                    pln_ctx._llm_backend = policy_backend
                elif mock_llm:
                    pln_ctx._llm_backend = env.llm_backend

                if runner == "planner":
                    stage = "planner"
                    plan, _, _, _ = produce_plan(
                        cfg.env.domain_file,
                        cfg.env.acts_file,
                        cfg.env.problem_file,
                        acts,
                        plan_logic,
                        env,
                        pln_ctx,
                        obs,
                        custom_rollout_logic=None,
                        record_data=False,
                        planner_strategy=planner_strategy,
                    )
                    solved = bool(plan is not None and env.is_success())
                elif runner in {"direct", "policy"}:
                    stage = "policy_sequence" if runner == "policy" else "direct_sequence"
                    solved = _run_direct_sequence(
                        cfg, planner_strategy, plan_logic, env, pln_ctx
                    )
                else:
                    raise ValueError(f"Unknown runner: {runner}")

                if solved:
                    tasks_solved += 1
                else:
                    failure = _unsolved_failure(task_id, env)
                    failures.append(failure)
            except CollectionStageError as exc:
                failure = _failure_from_exception(task_id, exc.stage, exc.cause)
                failures.append(failure)
            except Exception as exc:
                failure = _failure_from_exception(task_id, stage, exc)
                failures.append(failure)
            finally:
                event_end_idx = len(trace_writer.read_all())
                episode_writer.write({
                    "task_id": task_id,
                    "attempt_id": attempt_id,
                    "started_at": episode_started_at,
                    "finished_at": _now_iso(),
                    "status": "solved" if solved else "failed",
                    "event_start_idx": event_start_idx,
                    "event_end_idx": event_end_idx,
                    "num_events": max(0, event_end_idx - event_start_idx),
                    "problem_spec_artifact_id": problem_spec_artifact_id,
                    "failure": failure,
                })
                try:
                    env.close()
                except Exception:
                    pass
    finally:
        try:
            env.close()
        except Exception:
            pass

    predictions_summary = None
    predictions_path = None
    if export_predictions:
        from opentamp.minimal_tamp.code_domain.scripts.export_swebench_predictions import (
            export_swebench_predictions,
        )

        predictions_path = Path(predictions_out) if predictions_out else (
            out_dir / "predictions.jsonl"
        )
        predictions_summary = export_swebench_predictions(
            trace=out_dir,
            out=predictions_path,
            model_name=f"opentamp-code-agent-{run_id}",
        )

    manifest = {
        "run_id": run_id,
        "started_at": started_at,
        "finished_at": _now_iso(),
        "git_commit": _git_value(["rev-parse", "HEAD"]),
        "branch": _git_value(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dataset": dataset,
        "split": split,
        "limit": limit,
        "runner": runner,
        "mock_llm": bool(mock_llm),
        "policy_model": str(policy_model) if policy_model else None,
        "task_ids": sorted(task_id_filter) if task_id_filter is not None else None,
        "exclude_task_ids": sorted(task_id_exclusions),
        "ablation": ablation,
        "inference_mode": "distilled_policy" if policy_model else (
            "mock_llm" if mock_llm else "llm"
        ),
        "docker_enabled": bool(domain_cfg.docker.enabled),
        "tasks_total": tasks_total,
        "tasks_solved": tasks_solved,
        "tasks_failed": max(tasks_total - tasks_solved, len(failures)),
        "failures": failures,
        "events_path": str(out_dir / "events.jsonl"),
        "episodes_path": str(out_dir / "episodes.jsonl"),
        "artifacts_dir": str(artifact_store.artifact_dir),
        "predictions_path": str(predictions_path) if predictions_path else None,
        "predictions": predictions_summary,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


class DeterministicMockLLMBackend:
    """Small deterministic backend for local smoke tests."""

    def localize(self, user_request, repo_path, **kwargs):
        candidates = []
        for root, _, files in os.walk(repo_path):
            for filename in files:
                if filename.endswith(".py"):
                    full_path = os.path.join(root, filename)
                    rel_path = os.path.relpath(full_path, repo_path)
                    candidates.append({
                        "file": rel_path,
                        "confidence": 1.0 if "util" in rel_path else 0.8,
                        "reason": "deterministic mock candidate",
                    })
        if not candidates:
            candidates.append({
                "file": "utils.py",
                "confidence": 0.5,
                "reason": "fallback mock candidate",
            })
        return sorted(candidates, key=lambda c: (-c["confidence"], c["file"]))

    def repair(self, user_request, file_path, file_content, repo_path,
               repair_context=None, **kwargs):
        return (
            f"--- a/{file_path}\n"
            f"+++ b/{file_path}\n"
            "@@ -1,2 +1,2 @@\n"
            " def buggy():\n"
            "-    return 'broken'\n"
            "+    return 'fixed'\n"
        )


def _run_direct_sequence(cfg, planner_strategy, plan_logic, env, pln_ctx):
    from opentamp.minimal_tamp.code_domain import code_samplers

    try:
        ot_objs = read_plan_from_files(
            cfg.env.domain_file,
            cfg.env.acts_file,
            cfg.env.problem_file,
            plan_logic,
            pln_ctx,
        )
        plan = planner_strategy.plan(ot_objs, label="code_collect_direct")
    except Exception as exc:
        raise CollectionStageError("planning", exc) from exc
    if plan is None:
        raise CollectionStageError("planning", RuntimeError("planner returned no plan"))
    plan._pln_ctx = pln_ctx

    samplers = {
        "localize": code_samplers.localize_sampler,
        "repair": code_samplers.repair_sampler,
        "validate": code_samplers.validate_sampler,
    }
    action_indices = {action.name: idx for idx, action in enumerate(plan.actions)}
    required_actions = ("localize", "repair", "validate")
    missing_actions = [name for name in required_actions if name not in action_indices]
    if missing_actions:
        raise CollectionStageError(
            "planning",
            RuntimeError(f"direct sequence missing actions: {missing_actions}"),
        )

    _run_sampled_action(
        plan, action_indices["localize"], pln_ctx, plan_logic, samplers
    )
    repair_idx = action_indices["repair"]
    validate_idx = action_indices["validate"]
    for attempt in range(DIRECT_REPAIR_VALIDATE_ATTEMPTS):
        patch_failures_before = _patch_failure_count(pln_ctx)
        try:
            _run_sampled_action(plan, repair_idx, pln_ctx, plan_logic, samplers)
        except CollectionStageError as exc:
            if (
                exc.stage == "repair"
                and _patch_failure_count(pln_ctx) > patch_failures_before
            ):
                if attempt < DIRECT_REPAIR_VALIDATE_ATTEMPTS - 1:
                    plan_logic.modify_preds_from_failure(
                        [], pln_ctx, plan, repair_idx, env=env
                    )
                    continue
                return False
            raise
        if _observed_compile_failure(pln_ctx):
            if attempt < DIRECT_REPAIR_VALIDATE_ATTEMPTS - 1:
                plan_logic.modify_preds_from_failure(
                    [], pln_ctx, plan, repair_idx, env=env
                )
                continue
            return False

        _run_sampled_action(plan, validate_idx, pln_ctx, plan_logic, samplers)
        if env.is_success():
            return True
        if _local_validation_environment_invalid(pln_ctx):
            return False
        if attempt < DIRECT_REPAIR_VALIDATE_ATTEMPTS - 1:
            _preserve_selected_files_around_failure_update(
                pln_ctx,
                lambda: plan_logic.modify_preds_from_failure(
                    [], pln_ctx, plan, validate_idx, env=env
                ),
            )
    return bool(env.is_success())


def _run_sampled_action(plan, idx, pln_ctx, plan_logic, samplers):
    action = plan.actions[idx]
    sampler = samplers.get(action.name)
    if sampler is None:
        raise ValueError(f"No sampler for action: {action.name}")
    try:
        result = sampler(plan, idx, pln_ctx, None)
    except Exception as exc:
        raise CollectionStageError(action.name, exc) from exc
    if result is None:
        raise CollectionStageError(
            action.name,
            RuntimeError(f"{action.name} sampler returned no result"),
        )
    try:
        plan_logic.env_step(pln_ctx, plan, idx)
    except Exception as exc:
        raise CollectionStageError(action.name, exc) from exc


def _observed_compile_failure(pln_ctx):
    code_state = getattr(pln_ctx, "code_state", {}) or {}
    return bool(code_state.get("compile_observed")) and not bool(
        code_state.get("compiles", False)
    )


def _patch_failure_count(pln_ctx):
    attempt_state = getattr(pln_ctx, "attempt_state", None)
    return len(getattr(attempt_state, "patch_failures", []) or [])


def _local_validation_environment_invalid(pln_ctx):
    code_state = getattr(pln_ctx, "code_state", {}) or {}
    summary = code_state.get("validation_summary") or {}
    ignored_baseline = int(summary.get("ignored_baseline_failed_count") or 0)
    if ignored_baseline <= 0:
        return False
    status_counts = summary.get("status_counts", {}) or {}
    actionable_failure_count = sum(
        int(status_counts.get(status) or 0)
        for status in ("failed", "regression", "harness_error")
    )
    if actionable_failure_count > 0:
        code_state["validation_environment_warning"] = True
        code_state["validation_environment_warning_reason"] = (
            f"{ignored_baseline} pass-to-pass baseline tests failed before the "
            "agent patch was evaluated, but required tests still produced "
            "actionable failure output"
        )
        return False
    code_state["validation_environment_invalid"] = True
    code_state["validation_environment_invalid_reason"] = (
        f"{ignored_baseline} pass-to-pass baseline tests failed before the "
        "agent patch was evaluated"
    )
    return True


def _preserve_selected_files_around_failure_update(pln_ctx, update_fn):
    attempt_state = getattr(pln_ctx, "attempt_state", None)
    if attempt_state is None:
        update_fn()
        return
    selected = dict(getattr(attempt_state, "selected_filename_by_param", {}) or {})
    update_fn()
    attempt_state.selected_filename_by_param.update(selected)
    for file_name in selected.values():
        attempt_state.tried_files.add(file_name)


def _build_tamp_config(dataset, split, limit):
    suite = get_suite()
    cfg = suite.configs[0].clone()
    cfg.env.dataset_name = dataset
    cfg.env.dataset_split = split
    cfg.env.dataset_limit = limit
    cfg.planning.num_plans = limit
    cfg.planning.planner_strategy = "fixed_sequence"
    return cfg


def _load_policy_backend(policy_model):
    from opentamp.minimal_tamp.code_domain.policy_backend import (
        DistilledCodePolicyBackend,
    )
    return DistilledCodePolicyBackend(policy_model)


def _apply_ablation_flags(pln_ctx, env, ablation):
    if ablation.get("belief_off"):
        pln_ctx.belief = None
        if hasattr(env, "belief"):
            env.belief = None
    pln_ctx.disable_intent_judge = bool(ablation.get("judge_off"))
    setattr(env, "disable_intent_judge", bool(ablation.get("judge_off")))
    pln_ctx.observation_only = bool(ablation.get("observation_only"))
    setattr(env, "observation_only", bool(ablation.get("observation_only")))


def _store_populated_problem_spec(problem_file, plan_logic, pln_ctx,
                                  artifact_store, task_id, attempt_id):
    with open(problem_file) as f:
        problem_spec = json.load(f)
    plan_logic.populate_problem_file(problem_spec, pln_ctx)
    return artifact_store.put_json(
        "populated_problem_spec",
        problem_spec,
        metadata={
            "task_id": task_id,
            "attempt_id": attempt_id,
            "source_problem_file": str(problem_file),
        },
    )


def _prepare_out_dir(out_dir, force=False):
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise FileExistsError(f"Output directory exists and is not empty: {out_dir}")
    if out_dir.exists() and force:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


def _task_id_set(task_ids):
    if task_ids is None:
        return None
    if isinstance(task_ids, (str, Path)):
        path = Path(task_ids)
        if path.exists():
            with path.open() as f:
                ids = [line.strip() for line in f if line.strip()]
        else:
            ids = [item.strip() for item in str(task_ids).split(",")]
    else:
        ids = list(task_ids)
    return {str(task_id) for task_id in ids if str(task_id)}


def _git_value(args):
    try:
        return subprocess.check_output(["git"] + args, text=True).strip()
    except Exception:
        return "unknown"


class CollectionStageError(RuntimeError):
    """Preserve the stage where collection failed."""

    def __init__(self, stage, cause):
        super().__init__(f"{stage}: {cause}")
        self.stage = stage
        self.cause = cause


def _failure_from_exception(task_id, stage, exc):
    return {
        "task_id": task_id,
        "stage": stage or "collection",
        "reason": f"{type(exc).__name__}: {exc}",
    }


def _unsolved_failure(task_id, env):
    code_state = getattr(env, "code_state", {}) or {}
    test_results = getattr(env, "test_results", {}) or {}
    if code_state.get("compile_observed") and not code_state.get("compiles", False):
        return {
            "task_id": task_id,
            "stage": "repair",
            "reason": "patch did not compile",
        }
    if code_state.get("validation_environment_invalid"):
        return {
            "task_id": task_id,
            "stage": "validate",
            "reason": code_state.get(
                "validation_environment_invalid_reason",
                "local validation environment failed baseline tests",
            ),
            "validation_summary": code_state.get("validation_summary") or {},
        }
    summary = code_state.get("validation_summary") or {}
    if summary and not summary.get("contract_passed", False):
        status_counts = summary.get("status_counts", {}) or {}
        if status_counts.get("failed") or status_counts.get("baseline_mismatch"):
            reason = "one or more fail-to-pass tests did not pass after repair"
        elif status_counts.get("regression"):
            reason = "one or more pass-to-pass tests regressed after repair"
        elif status_counts.get("harness_error"):
            reason = "one or more baseline-passing tests could not be rerun"
        elif status_counts.get("unresolved"):
            reason = "one or more required tests could not be executed"
        else:
            reason = "validation contract failed"
        return {
            "task_id": task_id,
            "stage": "validate",
            "reason": reason,
            "validation_summary": summary,
        }
    if test_results and not all(test_results.values()):
        return {
            "task_id": task_id,
            "stage": "validate",
            "reason": "one or more target tests failed",
        }
    return {
        "task_id": task_id,
        "stage": "validate",
        "reason": "task did not reach success",
    }


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--out", default="experiment_logs/code_data/smoke_001")
    parser.add_argument("--config", default=None, help="Optional code-domain YAML config")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--runner", choices=["direct", "planner", "policy"], default="direct")
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--no-docker", action="store_true")
    parser.add_argument(
        "--policy-model",
        default=None,
        help="Run samplers with a distilled policy directory instead of an LLM.",
    )
    parser.add_argument(
        "--policy",
        default=None,
        help="Alias for --policy-model; intended for --runner policy.",
    )
    parser.add_argument(
        "--task-ids-file",
        default=None,
        help="Optional newline-delimited task ids to include from the loaded split.",
    )
    parser.add_argument(
        "--exclude-task-ids-file",
        default=None,
        help="Optional newline-delimited task ids to exclude from the loaded split.",
    )
    parser.add_argument(
        "--belief-off",
        action="store_true",
        help="Disable intent belief injection and belief updates for this run.",
    )
    parser.add_argument(
        "--judge-off",
        action="store_true",
        help="Disable LLM-as-judge intent checks; observed tests remain the success signal.",
    )
    parser.add_argument(
        "--observation-only",
        action="store_true",
        help="Mark this run as using the observation-only policy ablation.",
    )
    parser.add_argument(
        "--no-export-predictions",
        action="store_true",
        help="Do not write SWE-bench predictions.jsonl after collection.",
    )
    parser.add_argument(
        "--predictions-out",
        default=None,
        help="Optional explicit path for exported SWE-bench predictions JSONL.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    manifest = collect_code_data(
        dataset=args.dataset,
        split=args.split,
        limit=args.limit,
        out=args.out,
        config_path=args.config,
        force=args.force,
        runner=args.runner,
        mock_llm=args.mock_llm,
        no_docker=args.no_docker,
        policy_model=args.policy or args.policy_model,
        task_ids=args.task_ids_file,
        exclude_task_ids=args.exclude_task_ids_file,
        belief_off=args.belief_off,
        judge_off=args.judge_off,
        observation_only=args.observation_only,
        export_predictions=not args.no_export_predictions,
        predictions_out=args.predictions_out,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
