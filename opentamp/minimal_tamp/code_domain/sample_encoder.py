"""Structured sample encoder for code-domain planner traces."""

import time

import numpy as np

from opentamp.minimal_tamp.core.sample_encoder import SampleEncoder, to_jsonable


class CodeSampleEncoder(SampleEncoder):
    """Encode planner-level code actions into JSONL-friendly events."""

    def __init__(self, artifact_store=None):
        self.artifact_store = artifact_store

    def encode_event(self, action_name, pln_ctx, observation=None, outcome=None,
                     duration_sec=None, api_cost_estimate=0.0):
        attempt_state = getattr(pln_ctx, "attempt_state", None)
        event = {
            "task_id": _task_id(pln_ctx),
            "action_name": action_name,
            "attempt_id": getattr(pln_ctx, "attempt_id", None),
            "user_request": getattr(pln_ctx, "user_request", ""),
            "timestamp": time.time(),
            "belief": _belief_summary(getattr(pln_ctx, "belief", None)),
            "outcome": to_jsonable(outcome or {}),
            "duration_sec": duration_sec,
            "api_cost_estimate": float(api_cost_estimate or 0.0),
            "fail_to_pass_tests": list(getattr(pln_ctx, "fail_to_pass_tests", []) or []),
            "pass_to_pass_tests": list(getattr(pln_ctx, "pass_to_pass_tests", []) or []),
        }
        if observation is not None:
            event["obs"] = to_jsonable(np.asarray(observation, dtype=np.float32))

        selected_file = _selected_file(attempt_state)
        if selected_file is not None:
            event["selected_file"] = selected_file

        if action_name == "localize":
            event.update(self._localize_labels(attempt_state, selected_file))
        elif action_name == "repair":
            event.update(self._repair_labels(pln_ctx, attempt_state, selected_file))
        elif action_name == "validate":
            event.update(self._validate_labels(pln_ctx))

        return to_jsonable(event)

    def _localize_labels(self, attempt_state, selected_file):
        candidate_files = _candidate_files(attempt_state)
        event = {
            "candidate_files": candidate_files,
            "candidate_file_context": _candidate_file_context(attempt_state, candidate_files),
            "selected_file_index": (
                candidate_files.index(selected_file)
                if selected_file in candidate_files else None
            ),
            "prompt_artifact_id": _artifact(attempt_state, "localize_prompt"),
            "response_artifact_id": _artifact(attempt_state, "localize_response"),
        }
        return event

    def _repair_labels(self, pln_ctx, attempt_state, selected_file):
        patch_label, patch_artifact_id = _patch_info(attempt_state)
        top = _top_hypothesis(getattr(pln_ctx, "belief", None))
        code_state = getattr(pln_ctx, "code_state", {}) or {}
        return {
            "selected_file": selected_file,
            "strategy_label": getattr(top, "fix_strategy", None),
            "patch_label": patch_label,
            "patch_artifact_id": patch_artifact_id or code_state.get("diff_artifact_id"),
            "repo_diff_label": code_state.get("repo_diff") or patch_label,
            "repo_diff_artifact_id": code_state.get("repo_diff_artifact_id"),
            "compile_output_artifact_id": code_state.get("compile_output_artifact_id"),
            "prompt_artifact_id": _artifact(attempt_state, "repair_prompt"),
            "response_artifact_id": _artifact(attempt_state, "repair_response"),
            "patch_validation_failure_artifact_id": _artifact(
                attempt_state, "patch_validation_failure"
            ),
            "compiles": bool(code_state.get("compiles", False)),
        }

    def _validate_labels(self, pln_ctx):
        test_results = dict(getattr(pln_ctx, "test_results", {}) or {})
        code_state = getattr(pln_ctx, "code_state", {}) or {}
        validation_summary = code_state.get("validation_summary")
        all_tests = (
            list(getattr(pln_ctx, "fail_to_pass_tests", []) or [])
            + list(getattr(pln_ctx, "pass_to_pass_tests", []) or [])
        )
        if validation_summary is not None:
            all_tests_pass = bool(validation_summary.get("contract_passed", False))
        else:
            all_tests_pass = bool(all_tests) and all(test_results.get(t, False) for t in all_tests)
        return {
            "test_results": to_jsonable(test_results),
            "validation_results": to_jsonable(code_state.get("validation_results", {})),
            "validation_summary": to_jsonable(validation_summary or {}),
            "all_tests_pass": all_tests_pass,
            "test_output_artifact_id": _artifact(
                getattr(pln_ctx, "attempt_state", None), "validate_test_output"
            ) or code_state.get("test_output_artifact_id"),
            "baseline_test_execution_output_artifact_id": (
                code_state.get("baseline_test_execution_output_artifact_id")
            ),
            "test_execution_output_artifact_id": (
                code_state.get("test_execution_output_artifact_id")
            ),
            "validation_results_artifact_id": (
                code_state.get("validation_results_artifact_id")
            ),
            "validation_summary_artifact_id": (
                code_state.get("validation_summary_artifact_id")
            ),
        }


def _task_id(pln_ctx):
    task = getattr(pln_ctx, "task", None)
    return getattr(task, "instance_id", None) or getattr(pln_ctx, "task_id", "unknown")


def _belief_summary(belief):
    top = _top_hypothesis(belief)
    return {
        "top_description": getattr(top, "description", None),
        "top_strategy": getattr(top, "fix_strategy", None),
        "confidence": getattr(top, "confidence", None),
        "num_hypotheses": len(getattr(belief, "hypotheses", []) or []),
        "certain": bool(belief.is_certain()) if belief is not None else False,
    }


def _top_hypothesis(belief):
    if belief is None or not getattr(belief, "hypotheses", None):
        return None
    return belief.top_hypothesis()


def _selected_file(attempt_state):
    if attempt_state is None:
        return None
    filenames = getattr(attempt_state, "selected_filename_by_param", {}) or {}
    for _, filename in filenames.items():
        if filename:
            return filename
    return None


def _candidate_files(attempt_state):
    if attempt_state is None:
        return []
    files = getattr(attempt_state, "candidate_files", None) or []
    out = []
    for candidate in files:
        if isinstance(candidate, dict):
            fname = candidate.get("file")
        else:
            fname = candidate
        if fname:
            out.append(fname)
    return out


def _candidate_file_context(attempt_state, candidate_files):
    if attempt_state is None:
        return {}
    contexts = getattr(attempt_state, "candidate_file_context", None) or {}
    return {
        path: contexts.get(path, "")
        for path in candidate_files
    }


def _patch_info(attempt_state):
    if attempt_state is None:
        return None, None
    patches = getattr(attempt_state, "sampled_patch_by_param", {}) or {}
    artifact_ids = getattr(attempt_state, "artifact_ids", {}) or {}
    for param_name, patch in patches.items():
        return patch, artifact_ids.get(f"patch:{param_name}") or artifact_ids.get("repair_patch")
    return None, artifact_ids.get("repair_patch")


def _artifact(attempt_state, key):
    if attempt_state is None:
        return None
    artifact_ids = getattr(attempt_state, "artifact_ids", {}) or {}
    return artifact_ids.get(key)
