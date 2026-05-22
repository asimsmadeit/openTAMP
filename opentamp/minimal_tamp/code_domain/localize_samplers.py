"""Localization sampler and repository-ranking helpers."""

from opentamp.minimal_tamp.code_domain.sampler_common import (
    STOPWORDS,
    _apply_belief_to_request,
    _contains_identifier_assignment,
    _first_param_of_type,
    _float_confidence,
    _get_attempt_state,
    _get_backend,
    _is_test_path,
    _matched_excerpt,
    _passthrough_param_dict,
    _pick_untried_candidate,
    _read_file_from_repo,
    _source_files,
    _store_artifact,
)


def localize_sampler(plan, a_num, pln_ctx, param_group):
    """Ask LLM to pick a file; stash filename in attempt state by param name."""
    repo_path = getattr(pln_ctx, "repo_path", None)
    if repo_path is None:
        return None

    backend = _get_backend(pln_ctx)
    if backend is None:
        return None

    attempt_state = _get_attempt_state(pln_ctx)
    biased_request = _apply_belief_to_request(
        pln_ctx, pln_ctx.user_request, scope="localize", attempt_state=attempt_state
    )
    test_names = _localization_test_names(pln_ctx)
    localization_context = _build_localization_context(
        repo_path,
        biased_request,
        test_names=test_names,
    )
    _store_artifact(
        pln_ctx,
        attempt_state,
        "localize_prompt",
        _format_localize_sampler_prompt(
            biased_request, test_names, localization_context
        ),
        action_name="localize",
        payload_type="text",
    )
    try:
        candidates = backend.localize(
            user_request=biased_request,
            repo_path=repo_path,
            localization_context=localization_context,
            test_names=test_names,
        )
    except Exception as exc:
        print(f"[localize_sampler] LLM error: {type(exc).__name__}: {exc}")
        return None

    candidates = _merge_localization_candidates(
        candidates, localization_context, repo_path
    )
    if not candidates:
        return None
    attempt_state.record_candidate_files(candidates)
    attempt_state.record_candidate_file_context(
        _candidate_file_context(repo_path, candidates)
    )
    _store_artifact(
        pln_ctx,
        attempt_state,
        "localize_response",
        candidates,
        action_name="localize",
        payload_type="json",
    )

    target_file_param = _first_param_of_type(plan.actions[a_num], "File")
    if target_file_param is None:
        return None

    chosen = _pick_untried_candidate(candidates, pln_ctx, attempt_state)
    if chosen is None:
        return None

    attempt_state.record_filename(target_file_param.name, chosen)
    return _passthrough_param_dict(plan, a_num)


def _candidate_file_context(repo_path, candidates, max_chars=2000):
    contexts = {}
    for candidate in candidates or []:
        file_name = candidate.get("file") if isinstance(candidate, dict) else candidate
        if not file_name:
            continue
        contexts[file_name] = _read_file_from_repo(repo_path, file_name)[:max_chars]
    return contexts


def _localization_test_names(pln_ctx):
    fail_to_pass = list(getattr(pln_ctx, "fail_to_pass_tests", []) or [])
    if fail_to_pass:
        return fail_to_pass[:10]
    return list(getattr(pln_ctx, "pass_to_pass_tests", []) or [])[:5]


def _build_localization_context(repo_path, user_request, test_names=None,
                                max_candidates=20):
    """Rank likely implementation files using issue/test lexical evidence."""
    import os

    if not repo_path or not os.path.isdir(repo_path):
        return []

    query_text = " ".join([user_request or ""] + list(test_names or []))
    tokens = _important_tokens(query_text)
    if not tokens:
        return []

    candidates = []
    for path in _source_files(repo_path):
        content = _read_file_from_repo(repo_path, path)
        if not content:
            continue
        score, matches = _localization_score(path, content, tokens)
        if score <= 0:
            continue
        candidates.append({
            "file": path,
            "score": score,
            "reason": _match_reason(matches),
            "excerpt": _matched_excerpt(content, matches),
        })
    candidates.sort(key=lambda c: (-c["score"], _is_test_path(c["file"]), c["file"]))
    return candidates[:max_candidates]


def _important_tokens(text):
    import re

    original = str(text or "")
    identifier_tokens = [
        token.lower()
        for token in re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", original)
        if len(token) >= 4
    ]
    split_text = re.sub(r"[_/.-]+", " ", original.lower())
    tokens = []
    for token in re.findall(r"[a-z][a-z0-9]{2,}", split_text):
        if token not in STOPWORDS:
            tokens.append(token)
    tokens.extend(identifier_tokens)
    return sorted(set(tokens))


def _localization_score(path, content, tokens):
    path_raw = path.lower()
    content_raw = content.lower()
    path_low = path_raw.replace("_", " ")
    content_low = content_raw.replace("_", " ")
    matches = []
    score = 0.0
    for token in tokens:
        if "_" in token:
            if token in path_raw:
                score += 12.0
                matches.append(token)
            if token in content_raw:
                score += 20.0
                if token not in matches:
                    matches.append(token)
                if _contains_identifier_assignment(content, [token.upper()]):
                    score += 35.0
            continue
        path_hit = token in path_low
        content_hits = content_low.count(token)
        if path_hit:
            score += 4.0
            matches.append(token)
        if content_hits:
            score += min(6.0, 0.8 * content_hits)
            if token not in matches:
                matches.append(token)
    if _is_test_path(path):
        score -= 20.0
    if path.endswith("__init__.py"):
        score -= 2.0
    return max(score, 0.0), matches[:12]


def _match_reason(matches):
    if not matches:
        return "matched repository text"
    return "matched terms: " + ", ".join(matches[:8])


def _merge_localization_candidates(llm_candidates, localization_context, repo_path):
    existing = set(_source_files(repo_path))
    merged = {}
    context_by_file = {
        item.get("file"): item
        for item in localization_context or []
        if item.get("file") in existing
    }
    max_score = max(
        [float(item.get("score", 0.0)) for item in context_by_file.values()] or [1.0]
    )
    for candidate in llm_candidates or []:
        if not isinstance(candidate, dict):
            continue
        file_name = candidate.get("file")
        if file_name not in existing:
            continue
        confidence = _float_confidence(candidate.get("confidence", 0.0))
        if file_name in context_by_file:
            confidence += 0.2 * (
                float(context_by_file[file_name].get("score", 0.0)) / max_score
            )
        if _is_test_path(file_name):
            confidence -= 0.25
        merged[file_name] = {
            "file": file_name,
            "confidence": max(0.0, min(1.0, confidence)),
            "reason": candidate.get("reason", "LLM candidate"),
        }

    for file_name, item in context_by_file.items():
        confidence = 0.95 * (float(item.get("score", 0.0)) / max_score)
        if _is_test_path(file_name):
            confidence -= 0.25
        current = merged.get(file_name)
        if current is None or confidence > current.get("confidence", 0.0):
            merged[file_name] = {
                "file": file_name,
                "confidence": max(0.0, min(0.95, confidence)),
                "reason": item.get("reason", "repository lexical match"),
            }

    return sorted(
        merged.values(),
        key=lambda c: (_is_test_path(c["file"]), -c.get("confidence", 0.0), c["file"]),
    )


def _format_localize_sampler_prompt(user_request, test_names, localization_context):
    lines = [user_request or "", "", "Target tests:"]
    lines.extend(f"- {test_name}" for test_name in (test_names or []))
    lines.append("")
    lines.append("Ranked repository candidates:")
    for item in localization_context[:20]:
        lines.append(
            f"- {item.get('file')} score={float(item.get('score', 0.0)):.2f} "
            f"{item.get('reason', '')}"
        )
    return "\n".join(lines)
