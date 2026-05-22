"""Repair sampler and failing-test context helpers."""

from opentamp.minimal_tamp.code_domain.patch_utils import validate_repair_patch
from opentamp.minimal_tamp.code_domain.sampler_common import (
    SOURCE_SUFFIXES,
    _apply_belief_to_request,
    _contains_identifier_assignment,
    _first_param_of_type,
    _get_attempt_state,
    _get_backend,
    _head_text,
    _is_test_path,
    _matched_excerpt,
    _passthrough_param_dict,
    _read_file_from_repo,
    _source_files,
    _store_artifact,
    _tail_text,
)


def repair_sampler(plan, a_num, pln_ctx, param_group):
    """Ask LLM for a patch against the file selected by localize_sampler."""
    repo_path = getattr(pln_ctx, "repo_path", None)
    if repo_path is None:
        return None

    action = plan.actions[a_num]
    target_file_param = _first_param_of_type(action, "File")
    if target_file_param is None:
        return None
    attempt_state = _get_attempt_state(pln_ctx)
    file_name = attempt_state.get_filename(target_file_param.name)
    if file_name is None:
        return None

    patch_param = _first_param_of_type(action, "Patch")
    if patch_param is None:
        return None

    backend = _get_backend(pln_ctx)
    if backend is None:
        return None

    file_content = _read_file_from_repo(repo_path, file_name)
    repair_context = _build_repair_context(pln_ctx, repo_path, file_name)
    analysis = _maybe_analyze_failure(
        backend, pln_ctx, repo_path, file_name, file_content,
        repair_context, attempt_state
    )
    if analysis:
        repair_context["failure_analysis"] = analysis
        revised_file = _valid_repair_target(repo_path, analysis.get("target_file"))
        if revised_file and revised_file != file_name:
            attempt_state.record_filename(target_file_param.name, revised_file)
            file_name = revised_file
            file_content = _read_file_from_repo(repo_path, file_name)
            repair_context = _build_repair_context(pln_ctx, repo_path, file_name)
            repair_context["failure_analysis"] = analysis

    biased_request = _apply_belief_to_request(
        pln_ctx, pln_ctx.user_request, scope="repair", attempt_state=attempt_state
    )
    _store_artifact(
        pln_ctx,
        attempt_state,
        "repair_prompt",
        _format_repair_sampler_prompt(biased_request, file_name, repair_context),
        action_name="repair",
        payload_type="text",
        metadata={"file": file_name},
    )
    try:
        patch = backend.repair(
            user_request=biased_request,
            file_path=file_name,
            file_content=file_content,
            repo_path=repo_path,
            repair_context=repair_context,
        )
    except Exception as exc:
        print(f"[repair_sampler] LLM error: {type(exc).__name__}: {exc}")
        return None

    if not patch or not patch.strip():
        return None

    response_artifact_id = _store_artifact(
        pln_ctx,
        attempt_state,
        "repair_response",
        patch,
        action_name="repair",
        payload_type="text",
        metadata={"file": file_name},
    )
    validation = validate_repair_patch(patch, repo_path=repo_path)
    patch = validation.normalized_patch
    if not validation.valid:
        failure_artifact_id = _store_artifact(
            pln_ctx,
            attempt_state,
            "patch_validation_failure",
            validation.to_dict(),
            action_name="repair",
            payload_type="json",
            metadata={
                "file": file_name,
                "response_artifact_id": response_artifact_id,
            },
        )
        attempt_state.record_patch_failure(
            patch, validation.to_dict(), artifact_id=failure_artifact_id
        )
        return None

    if patch in attempt_state.previous_patches:
        duplicate = {
            "valid": False,
            "stage": "duplicate",
            "reason": "duplicate patch attempt",
            "normalized_patch": patch,
        }
        failure_artifact_id = _store_artifact(
            pln_ctx,
            attempt_state,
            "patch_validation_failure",
            duplicate,
            action_name="repair",
            payload_type="json",
            metadata={
                "file": file_name,
                "response_artifact_id": response_artifact_id,
            },
        )
        attempt_state.record_patch_failure(
            patch, duplicate, artifact_id=failure_artifact_id
        )
        return None

    patch_artifact_id = _store_artifact(
        pln_ctx,
        attempt_state,
        "repair_patch",
        patch,
        action_name="repair",
        payload_type="text",
        metadata={
            "file": file_name,
            "patch_param": patch_param.name,
            "validation_stage": validation.stage,
        },
    )
    attempt_state.record_patch(patch_param.name, patch, artifact_id=patch_artifact_id)
    return _passthrough_param_dict(plan, a_num)


def _build_repair_context(pln_ctx, repo_path, file_name):
    """Collect failing-test evidence that should guide patch generation."""
    code_state = getattr(pln_ctx, "code_state", {}) or {}
    validation_results = code_state.get("validation_results") or {}
    target_tests = _repair_test_names(pln_ctx, validation_results)
    failing_tests = _failing_test_records(code_state, target_tests, validation_results)
    snippets = _test_source_snippets(repo_path, target_tests)
    previous_patches = list(
        getattr(_get_attempt_state(pln_ctx), "previous_patches", []) or []
    )
    evidence_text = _repair_evidence_text(
        getattr(pln_ctx, "user_request", ""),
        target_tests,
        failing_tests,
        snippets,
    )
    return {
        "selected_file": file_name,
        "target_tests": target_tests,
        "validation_summary": code_state.get("validation_summary") or {},
        "failing_tests": failing_tests,
        "test_snippets": snippets,
        "previous_patches": previous_patches[-3:],
        "patch_validation_failures": list(
            getattr(_get_attempt_state(pln_ctx), "patch_failures", []) or []
        )[-3:],
        "related_snippets": _related_identifier_snippets(
            repo_path, evidence_text, selected_file=file_name
        ),
    }


def _maybe_analyze_failure(backend, pln_ctx, repo_path, file_name, file_content,
                           repair_context, attempt_state):
    if not attempt_state.previous_patches:
        return None
    if not _has_post_patch_failure(repair_context):
        return None
    analyze = getattr(backend, "analyze_failure", None)
    if analyze is None:
        return None
    try:
        analysis = analyze(
            user_request=_apply_belief_to_request(
                pln_ctx,
                getattr(pln_ctx, "user_request", ""),
                scope="repair",
                attempt_state=attempt_state,
            ),
            file_path=file_name,
            file_content=file_content,
            repo_path=repo_path,
            repair_context=repair_context,
        )
    except Exception as exc:
        print(f"[repair_sampler] failure analysis error: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(analysis, dict) or not analysis:
        return None
    _store_artifact(
        pln_ctx,
        attempt_state,
        "failure_analysis",
        analysis,
        action_name="repair",
        payload_type="json",
        metadata={"file": file_name},
    )
    return analysis


def _has_post_patch_failure(repair_context):
    for record in repair_context.get("failing_tests") or []:
        post_patch = record.get("post_patch") or {}
        if post_patch and post_patch.get("passed") is False:
            return True
        if post_patch and post_patch.get("returncode") not in (None, 0):
            return True
    return False


def _valid_repair_target(repo_path, target_file):
    import os

    if not target_file or os.path.isabs(str(target_file)):
        return None
    normalized = os.path.normpath(str(target_file))
    if normalized.startswith("..") or normalized == ".":
        return None
    if not normalized.endswith(SOURCE_SUFFIXES):
        return None
    if _is_test_path(normalized):
        return None
    full_path = os.path.join(repo_path, normalized)
    return normalized if os.path.isfile(full_path) else None


def _repair_test_names(pln_ctx, validation_results=None):
    validation_results = validation_results or {}
    failed = [
        name for name, record in validation_results.items()
        if record.get("counts_for_success", True)
        and not record.get("passed", False)
    ]
    if failed:
        return failed[:5]
    fail_to_pass = list(getattr(pln_ctx, "fail_to_pass_tests", []) or [])
    if fail_to_pass:
        return fail_to_pass[:5]
    return list(validation_results.keys())[:5]


def _failing_test_records(code_state, target_tests, validation_results):
    baseline = code_state.get("baseline_test_execution_output") or {}
    post_patch = code_state.get("test_execution_output") or {}
    records = []
    for test_name in target_tests:
        validation = validation_results.get(test_name, {})
        baseline_record = _compact_execution_record(baseline.get(test_name))
        post_record = _compact_execution_record(post_patch.get(test_name))
        if not baseline_record and not post_record and not validation:
            continue
        records.append({
            "test_name": test_name,
            "status": validation.get("status"),
            "passed": validation.get("passed"),
            "pytest_name": (
                validation.get("pytest_name")
                or post_record.get("pytest_name")
                or baseline_record.get("pytest_name")
            ),
            "baseline": baseline_record,
            "post_patch": post_record,
        })
    return records


def _repair_evidence_text(user_request, target_tests, failing_tests, snippets):
    parts = [user_request or ""]
    parts.extend(target_tests or [])
    for record in failing_tests or []:
        for label in ("baseline", "post_patch"):
            execution = record.get(label) or {}
            parts.append(execution.get("stdout", ""))
            parts.append(execution.get("stderr", ""))
    for snippet in snippets or []:
        parts.append(snippet.get("snippet", ""))
    return "\n".join(str(part) for part in parts if part)


def _related_identifier_snippets(repo_path, evidence_text, selected_file=None,
                                 max_files=8, max_chars=1200):
    identifiers = _exact_identifiers(evidence_text)
    if not repo_path or not identifiers:
        return []
    snippets = []
    selected_file = selected_file or ""
    for path in _source_files(repo_path):
        if _is_test_path(path):
            continue
        content = _read_file_from_repo(repo_path, path)
        if not content:
            continue
        matches = [identifier for identifier in identifiers if identifier in content]
        if not matches:
            continue
        assignment_bonus = 1 if _contains_identifier_assignment(content, matches) else 0
        path_bonus = 1 if path == selected_file else 0
        snippets.append({
            "file": path,
            "identifiers": matches[:6],
            "assignment_match": bool(assignment_bonus),
            "snippet": _matched_excerpt(content, matches, max_chars=max_chars),
            "score": 10 * assignment_bonus + 2 * path_bonus + len(matches),
        })
    snippets.sort(key=lambda item: (-item["score"], item["file"]))
    return snippets[:max_files]


def _exact_identifiers(text):
    import re

    identifiers = re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", str(text or ""))
    return sorted(set(identifiers))


def _compact_execution_record(record, max_chars=2000):
    if not record:
        return {}
    return {
        "pytest_name": record.get("pytest_name"),
        "command": record.get("command"),
        "returncode": record.get("returncode"),
        "stdout": _tail_text(record.get("stdout", ""), max_chars=max_chars),
        "stderr": _tail_text(record.get("stderr", ""), max_chars=max_chars),
        "timed_out": bool(record.get("timed_out", False)),
        "executable": record.get("executable"),
        "passed": record.get("passed"),
    }


def _test_source_snippets(repo_path, test_names, max_chars=2500):
    snippets = []
    for test_name in test_names or []:
        path = _test_path_for_name(repo_path, test_name)
        if not path:
            continue
        content = _read_file_from_repo(repo_path, path)
        if not content:
            continue
        method = _test_method_name(test_name)
        snippets.append({
            "test_name": test_name,
            "path": path,
            "snippet": _snippet_for_symbol(content, method, max_chars=max_chars),
        })
    return snippets


def _test_path_for_name(repo_path, test_name):
    import os

    if not repo_path:
        return None

    candidates = []
    if "::" in test_name:
        path = test_name.split("::", 1)[0]
        if not path.endswith(".py"):
            path = f"{path}.py"
        candidates.append(path)

    match = _unittest_label_match(test_name)
    if match:
        dotted = match.group(2)
        module_parts = dotted.rsplit(".", 1)[0].split(".")
        module_path = "/".join(module_parts) + ".py"
        candidates.extend([module_path, f"tests/{module_path}"])

    for candidate in candidates:
        if os.path.isfile(os.path.join(repo_path, candidate)):
            return candidate

    method = _test_method_name(test_name)
    if not method:
        return None
    needle = f"def {method}"
    for path in _source_files(repo_path):
        if not _is_test_path(path):
            continue
        content = _read_file_from_repo(repo_path, path)
        if needle in content:
            return path
    return None


def _test_method_name(test_name):
    if "::" in test_name:
        return test_name.split("::")[-1]
    match = _unittest_label_match(test_name)
    if match:
        return match.group(1)
    return None


def _unittest_label_match(test_name):
    import re

    return re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s+\(([^)]+)\)$", str(test_name))


def _snippet_for_symbol(content, symbol, max_chars=2500):
    lines = str(content or "").splitlines()
    if not lines:
        return ""
    start_line = 0
    if symbol:
        needle = f"def {symbol}"
        for idx, line in enumerate(lines):
            if needle in line:
                start_line = max(0, idx - 3)
                break
    snippet = "\n".join(lines[start_line:start_line + 60])
    if len(snippet) <= max_chars:
        return snippet
    return snippet[:max_chars].rstrip()


def _format_repair_sampler_prompt(user_request, file_name, repair_context):
    lines = [user_request or "", "", f"Selected file: {file_name}", ""]
    analysis = repair_context.get("failure_analysis") or {}
    if analysis:
        lines.append("Failure analysis before this repair:")
        for key in ("summary", "mistake", "next_action", "target_file", "instructions"):
            if analysis.get(key):
                lines.append(f"- {key}: {analysis.get(key)}")
        lines.append("")
    target_tests = repair_context.get("target_tests") or []
    if target_tests:
        lines.append("Target failing tests:")
        lines.extend(f"- {test_name}" for test_name in target_tests)
        lines.append("")
    for record in repair_context.get("failing_tests") or []:
        lines.append(f"Execution evidence: {record.get('test_name')}")
        if record.get("status"):
            lines.append(f"  status: {record.get('status')}")
        for label in ("baseline", "post_patch"):
            execution = record.get(label) or {}
            if not execution:
                continue
            lines.append(f"  {label} returncode: {execution.get('returncode')}")
            if execution.get("stdout"):
                lines.append(f"  {label} stdout: {_tail_text(execution.get('stdout'), 800)}")
            if execution.get("stderr"):
                lines.append(f"  {label} stderr: {_tail_text(execution.get('stderr'), 800)}")
    snippets = repair_context.get("test_snippets") or []
    if snippets:
        lines.append("")
        lines.append("Relevant test source:")
        for snippet in snippets[:3]:
            lines.append(f"- {snippet.get('path')}")
            lines.append(_head_text(snippet.get("snippet", ""), 1800))
    related = repair_context.get("related_snippets") or []
    if related:
        lines.append("")
        lines.append("Related identifier hits:")
        for item in related[:6]:
            assignment = " assignment" if item.get("assignment_match") else ""
            identifiers = ", ".join(item.get("identifiers") or [])
            lines.append(f"- {item.get('file')} ({identifiers}){assignment}")
            lines.append(_head_text(item.get("snippet", ""), 1000))
    patches = repair_context.get("previous_patches") or []
    if patches:
        lines.append("")
        lines.append("Rejected patch attempts:")
        for idx, patch in enumerate(patches[-3:], start=1):
            lines.append(f"Patch {idx}:")
            lines.append(_tail_text(patch, 1200))
    patch_failures = repair_context.get("patch_validation_failures") or []
    if patch_failures:
        lines.append("")
        lines.append("Patch format/apply failures to avoid:")
        for failure in patch_failures[-3:]:
            lines.append(
                f"- {failure.get('stage', 'patch')} failure: "
                f"{_tail_text(failure.get('reason', ''), 600)}"
            )
    return "\n".join(lines)
