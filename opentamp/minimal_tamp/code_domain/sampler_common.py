"""Shared helpers for code-domain samplers."""

import numpy as np

from opentamp.minimal_tamp.code_domain.domain_config import SamplerConfig


_DEFAULT_SAMPLER_CONFIG = SamplerConfig()
SOURCE_SUFFIXES = _DEFAULT_SAMPLER_CONFIG.source_suffixes
SKIP_DIRS = set(_DEFAULT_SAMPLER_CONFIG.skip_dirs)
STOPWORDS = set(_DEFAULT_SAMPLER_CONFIG.stopwords)


def reset_sampler_cache(pln_ctx=None):
    """Clear sampler side-channel state for a planning context."""
    if pln_ctx is not None:
        _get_attempt_state(pln_ctx).reset()


def get_sampled_filename(param_name, pln_ctx=None):
    if pln_ctx is None:
        return None
    return _get_attempt_state(pln_ctx).get_filename(param_name)


def get_sampled_patch(param_name, pln_ctx=None):
    if pln_ctx is None:
        return None
    return _get_attempt_state(pln_ctx).get_patch(param_name)


def _read_file_from_repo(repo_path, file_name):
    """Return file contents, or empty string if unreadable."""
    import os

    full_path = os.path.join(repo_path, file_name)
    if os.path.isfile(full_path):
        try:
            with open(full_path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""
    return ""


def _source_files(repo_path, max_files=2000):
    import os

    files = []
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".") and d not in SKIP_DIRS
        ]
        for filename in filenames:
            if not filename.endswith(SOURCE_SUFFIXES):
                continue
            full_path = os.path.join(root, filename)
            rel_path = os.path.relpath(full_path, repo_path)
            files.append(rel_path)
            if len(files) >= max_files:
                return files
    return files


def _contains_identifier_assignment(content, identifiers):
    import re

    for identifier in identifiers:
        if re.search(rf"\b{re.escape(identifier)}\b\s*=", content):
            return True
    return False


def _matched_excerpt(content, matches, max_chars=900):
    if not content:
        return ""
    low = content.lower().replace("_", " ")
    idx = -1
    for token in matches or []:
        idx = low.find(token)
        if idx >= 0:
            break
    if idx < 0:
        return content[:max_chars]
    start = max(0, idx - max_chars // 3)
    end = min(len(content), start + max_chars)
    return content[start:end]


def _float_confidence(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _is_test_path(path):
    parts = str(path or "").lower().split("/")
    basename = parts[-1] if parts else ""
    return (
        "tests" in parts
        or "test" in parts
        or basename.startswith("test_")
        or basename.endswith("_test.py")
    )


def _tail_text(text, max_chars=2000):
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def _head_text(text, max_chars=1800):
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def validate_sampler(plan, a_num, pln_ctx, param_group):
    """No-op sampler for validate actions."""
    return _passthrough_param_dict(plan, a_num)


def _get_backend(pln_ctx):
    backend = getattr(pln_ctx, "_llm_backend", None)
    if backend is not None:
        return backend
    try:
        from opentamp.minimal_tamp.code_domain.domain_config import CodeDomainConfig
        from opentamp.minimal_tamp.code_domain.llm_backend import LLMBackend

        cfg = CodeDomainConfig.load()
        return LLMBackend(cfg.llm)
    except Exception as exc:
        print(f"[samplers] backend init failed: {type(exc).__name__}: {exc}")
        return None


def _first_param_of_type(action, type_name):
    for p in action.params:
        if getattr(p, "_type", None) == type_name:
            return p
        if hasattr(p, "get_type") and p.get_type() == type_name:
            return p
    return None


def _get_attempt_state(pln_ctx):
    attempt_state = getattr(pln_ctx, "attempt_state", None)
    if attempt_state is None:
        from opentamp.minimal_tamp.code_domain.attempt_state import CodeAttemptState

        attempt_state = CodeAttemptState()
        setattr(pln_ctx, "attempt_state", attempt_state)
    return attempt_state


def _apply_belief_to_request(pln_ctx, user_request, scope, attempt_state=None):
    """Fold the current belief's top hypothesis into the LLM prompt."""
    belief = getattr(pln_ctx, "belief", None)
    if belief is None or not getattr(belief, "hypotheses", None):
        return user_request

    top = belief.top_hypothesis()
    if top is None:
        return user_request
    attempt_state = attempt_state or _get_attempt_state(pln_ctx)

    lines = [user_request, ""]
    lines.append("---")
    lines.append("Planner belief (most-likely interpretation of the task):")
    if getattr(top, "description", ""):
        lines.append(f"  Description: {top.description}")
    if getattr(top, "fix_strategy", ""):
        lines.append(f"  Strategy: {top.fix_strategy}")
    if getattr(top, "target_files", None):
        lines.append(f"  Likely target files: {', '.join(top.target_files)}")
    lines.append(f"  Confidence: {top.confidence:.2f}")

    if scope == "localize" and attempt_state.tried_files:
        lines.append(
            f"  Files already tried and rejected: "
            f"{', '.join(sorted(attempt_state.tried_files))}"
        )
        lines.append("  Prefer files consistent with the strategy above.")
    elif scope == "repair" and attempt_state.previous_patches:
        lines.append(
            f"  Previous patch attempts: {len(attempt_state.previous_patches)} "
            f"(all rejected — produce something materially different, "
            f"ideally aligned with the strategy above)."
        )

    return "\n".join(lines)


def _pick_untried_candidate(candidates, pln_ctx, attempt_state=None):
    """Prefer files aligned with the top belief hypothesis; skip prior tries."""
    attempt_state = attempt_state or _get_attempt_state(pln_ctx)
    belief = getattr(pln_ctx, "belief", None)
    preferred_files = set()
    if belief is not None and getattr(belief, "hypotheses", None):
        top = belief.top_hypothesis()
        if top is not None and top.target_files:
            preferred_files = set(top.target_files)

    ranked = sorted(
        candidates,
        key=lambda c: (
            c.get("file") in attempt_state.tried_files,
            c.get("file") not in preferred_files,
            -c.get("confidence", 0.0),
        ),
    )
    for c in ranked:
        fname = c.get("file")
        if fname and fname not in attempt_state.tried_files:
            return fname
    for c in ranked:
        fname = c.get("file")
        if fname:
            return fname
    return None


def _store_artifact(pln_ctx, attempt_state, key, payload, action_name,
                    payload_type="text", metadata=None):
    store = getattr(pln_ctx, "artifact_store", None)
    if store is None:
        return None
    merged_metadata = {
        "task_id": _task_id(pln_ctx),
        "action_name": action_name,
    }
    merged_metadata.update(metadata or {})
    if payload_type == "json":
        artifact_id = store.put_json(key, payload, metadata=merged_metadata)
    else:
        artifact_id = store.put_text(key, payload, metadata=merged_metadata)
    attempt_state.record_artifact(key, artifact_id)
    return artifact_id


def _task_id(pln_ctx):
    task = getattr(pln_ctx, "task", None)
    return getattr(task, "instance_id", None) or getattr(pln_ctx, "task_id", "unknown")


def _passthrough_param_dict(plan, a_num):
    """Return current param values sliced as fill_param_with_sample expects."""
    action = plan.actions[a_num]
    ts = action.active_timesteps
    out = {}
    for p in action.params:
        attr_dict = {}
        for attr in p.attrs:
            if attr in ("name", "_type"):
                continue
            val = getattr(p, attr)
            if not p.is_symbol() and isinstance(val, np.ndarray):
                attr_dict[attr] = val[:, ts[0] + 1:ts[1] + 1].copy()
            else:
                attr_dict[attr] = val
        out[p.name] = attr_dict
    return out
