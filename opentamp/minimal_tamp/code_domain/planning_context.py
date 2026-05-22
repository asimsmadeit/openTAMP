"""Planning-context factory and PDDL-safe task symbols for the code domain."""

import hashlib
import re

import numpy as np

from opentamp.minimal_tamp.code_domain.attempt_state import CodeAttemptState
from opentamp.minimal_tamp.code_domain.belief import IntentBelief, IntentHypothesis


class CodePlnCtx:
    """Planning context for the coding domain.

    Analogous to Nav2DBeliefPlnCtx but for code state instead of robot
    position and belief particles.
    """

    def __init__(self, user_request="", code_state=None, test_results=None,
                 fail_to_pass_tests=None, pass_to_pass_tests=None,
                 belief=None, attempt_state=None, artifact_store=None,
                 trace_writer=None, attempt_id=None):
        self.user_request = user_request
        self.code_state = code_state if code_state is not None else {
            "files": {},
            "diff": "",
            "compiles": False,
            "compile_observed": False,
            "ready_to_validate": False,
            "test_output": "",
            "compile_output": None,
            "baseline_test_execution_output": None,
            "test_execution_output": None,
            "validation_results": {},
            "validation_summary": None,
        }
        self.test_results = test_results if test_results is not None else {}
        self.fail_to_pass_tests = (
            fail_to_pass_tests if fail_to_pass_tests is not None else []
        )
        self.pass_to_pass_tests = (
            pass_to_pass_tests if pass_to_pass_tests is not None else []
        )
        self.belief = belief
        self.attempt_state = (
            attempt_state if attempt_state is not None else CodeAttemptState()
        )
        self.artifact_store = artifact_store
        self.trace_writer = trace_writer
        self.attempt_id = attempt_id
        self.test_name_by_symbol = {}
        self.test_symbol_by_name = {}

    def get_state_inds(self):
        """Return the minimal sampler-interface state index map."""
        return {
            ("code_repo", "value"): np.arange(1),
        }


def get_plan_ctx(env, trajectory=None, model_save_path=None,
                 acts=None, config=None, model_locks=None):
    """Create a CodePlnCtx from the environment."""
    pln_ctx = CodePlnCtx()

    if hasattr(env, "user_request"):
        pln_ctx.user_request = env.user_request
    if hasattr(env, "fail_to_pass_tests"):
        pln_ctx.fail_to_pass_tests = env.fail_to_pass_tests
    if hasattr(env, "pass_to_pass_tests"):
        pln_ctx.pass_to_pass_tests = env.pass_to_pass_tests
    if hasattr(env, "code_state"):
        pln_ctx.code_state = env.code_state
    if hasattr(env, "test_results"):
        pln_ctx.test_results = env.test_results
    if hasattr(env, "artifact_store"):
        pln_ctx.artifact_store = env.artifact_store

    if pln_ctx.user_request:
        known_files = [
            fname for fname, info
            in pln_ctx.code_state.get("files", {}).items()
            if info.get("exists", False)
        ]
        default_hypothesis = IntentHypothesis(
            description=pln_ctx.user_request,
            target_files=known_files,
            fix_strategy="fix_logic",
            confidence=1.0,
        )
        pln_ctx.belief = IntentBelief(hypotheses=[default_hypothesis])

    return pln_ctx


def test_symbol(pln_ctx, test_name, index=0):
    """Return a PDDL-safe symbol for an arbitrary test identifier."""
    if test_name in pln_ctx.test_symbol_by_name:
        return pln_ctx.test_symbol_by_name[test_name]
    base = re.sub(r"[^A-Za-z0-9_]+", "_", str(test_name).lower()).strip("_")
    if not base or base[0].isdigit():
        base = f"test_{base}"
    digest = hashlib.sha1(str(test_name).encode("utf-8")).hexdigest()[:8]
    symbol = f"{base[:48]}_{index}_{digest}"
    pln_ctx.test_symbol_by_name[test_name] = symbol
    pln_ctx.test_name_by_symbol[symbol] = test_name
    return symbol


_test_symbol = test_symbol
