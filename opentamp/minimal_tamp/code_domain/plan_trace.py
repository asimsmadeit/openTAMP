"""Trace-event helpers for code-domain planning logic."""

import numpy as np

from opentamp.minimal_tamp.code_domain.constants import (
    ACTION_LOCALIZE,
    ACTION_REPAIR,
    ACTION_VALIDATE,
)


def record_trace_event(pln_ctx, plan, a_num, action_name, env=None):
    trace_writer = getattr(pln_ctx, "trace_writer", None)
    if trace_writer is None:
        return
    from opentamp.minimal_tamp.code_domain.sample_encoder import CodeSampleEncoder

    observation = None
    if env is not None and hasattr(env, "get_state"):
        observation = env.get_state()
    elif hasattr(pln_ctx, "code_state"):
        observation = observation_from_context(pln_ctx)
    encoder = CodeSampleEncoder(
        artifact_store=getattr(pln_ctx, "artifact_store", None)
    )
    trace_writer.write(
        encoder.encode_event(
            action_name,
            pln_ctx,
            observation=observation,
            outcome=action_outcome(pln_ctx, action_name),
        )
    )


def observation_from_context(pln_ctx):
    try:
        from opentamp.minimal_tamp.code_domain.code_env import CodeEnv

        obs = np.zeros(CodeEnv.MAX_FILES + 1 + CodeEnv.MAX_TESTS + 1, dtype=np.float32)
        file_names = sorted(
            pln_ctx.code_state.get("files", {}).keys()
        )[:CodeEnv.MAX_FILES]
        for i, fname in enumerate(file_names):
            if pln_ctx.code_state["files"][fname].get("exists", False):
                obs[i] = 1.0
        obs[CodeEnv.MAX_FILES] = (
            1.0 if pln_ctx.code_state.get("compiles", False) else 0.0
        )
        test_offset = CodeEnv.MAX_FILES + 1
        all_tests = (
            getattr(pln_ctx, "fail_to_pass_tests", [])
            + getattr(pln_ctx, "pass_to_pass_tests", [])
        )[:CodeEnv.MAX_TESTS]
        for i, tname in enumerate(all_tests):
            obs[test_offset + i] = (
                1.0 if pln_ctx.test_results.get(tname, False) else 0.0
            )
        belief_idx = CodeEnv.MAX_FILES + 1 + CodeEnv.MAX_TESTS
        if pln_ctx.belief is not None:
            obs[belief_idx] = 1.0 if pln_ctx.belief.is_certain() else 0.0
        return obs
    except Exception:
        return None


def action_outcome(pln_ctx, action_name):
    if action_name == ACTION_LOCALIZE:
        selected = None
        attempt_state = getattr(pln_ctx, "attempt_state", None)
        if attempt_state is not None:
            filenames = getattr(attempt_state, "selected_filename_by_param", {})
            selected = next((fname for fname in filenames.values() if fname), None)
        files = pln_ctx.code_state.get("files", {})
        return {"success": bool(selected and selected in files)}
    if action_name == ACTION_REPAIR:
        return {
            "compiles": bool(pln_ctx.code_state.get("compiles", False)),
            "compile_observed": bool(pln_ctx.code_state.get("compile_observed", False)),
            "patch_applied": bool(pln_ctx.code_state.get("diff", "")),
        }
    if action_name == ACTION_VALIDATE:
        summary = pln_ctx.code_state.get("validation_summary")
        if summary is not None:
            return {
                "all_tests_pass": bool(summary.get("contract_passed", False)),
                "validation_summary": dict(summary),
            }
        all_tests = (
            getattr(pln_ctx, "fail_to_pass_tests", [])
            + getattr(pln_ctx, "pass_to_pass_tests", [])
        )
        return {
            "all_tests_pass": bool(all_tests) and all(
                pln_ctx.test_results.get(t, False) for t in all_tests
            )
        }
    return {}
