"""
Predicate classes for the coding agent domain.

These predicates evaluate whether code satisfies various conditions during
planning. They follow the same pattern as CertainTargLoc in
sample_domain_predicates.py: dummy math expressions with real logic in test().

Predicates access state through self.env (the planning context / CodePlnCtx),
which holds user_request, code_state, test_results, and SWE-bench test lists.

Layer 1 (deterministic, checked first):
    FileExists, CodeCompiles, TestPasses, AllTestsPass

Planning-only predicates:
    ReadyToValidate — lets the symbolic planner order repair before validate
    without claiming the code compiles before execution observes it.

Layer 2 (semantic, checked last):
    UserIntentSatisfied — LLM-as-judge via DeepEval G-Eval
"""

import os
from collections import OrderedDict

import numpy as np
from sco_py.expr import AffExpr, EqExpr

from opentamp.core.util_classes.common_predicates import ExprPredicate


# ---------------------------------------------------------------------------
# Helper: build a dummy constraint expression (0 == 0)
# Used by all predicates since there's no trajectory optimization for code.
# ---------------------------------------------------------------------------

def _dummy_expr_1d(param, attr_name="value"):
    """Return (expr, attr_inds) for a 1D dummy constraint on param."""
    attr_inds = OrderedDict([(param, [(attr_name, np.array([0], dtype=np.int_))])])
    A = np.zeros((1, 1))
    b = np.zeros((1, 1))
    e = EqExpr(AffExpr(A, b), np.zeros((1, 1)))
    return e, attr_inds


# ===========================================================================
# Layer 1: Deterministic predicates (cheap, checked first)
# ===========================================================================

class FileExists(ExprPredicate):
    """Check whether a file exists on disk.

    Reads file path from self.env.code_state["files"] dict keyed by
    the File parameter's name.

    Priority: -2 (checked first — cheapest predicate).
    """

    def __init__(self, name, params, expected_param_types,
                 env=None, sess=None, debug=False):
        (self.file,) = params
        e, attr_inds = _dummy_expr_1d(self.file)
        super().__init__(
            name, e, attr_inds, params, expected_param_types,
            env=env, debug=debug, priority=-2,
        )

    def test(self, time, negated=False, tol=None):
        if self.env is None or not hasattr(self.env, "code_state"):
            result = False
        else:
            files = self.env.code_state.get("files", {})
            # Check if this file's name is registered in the code state
            result = self.file.name in files and files[self.file.name].get("exists", False)

        return (not result) if negated else result


class CodeCompiles(ExprPredicate):
    """Check whether the code repo has no syntax errors.

    Reads only observed compilation status from env.code_state["compiles"].
    Sampler output is not evidence that code compiles; CodeEnv/DockerRunner
    must execute the patch and set the observed state.

    Priority: -1 (checked after FileExists).
    """

    def __init__(self, name, params, expected_param_types,
                 env=None, sess=None, debug=False):
        (self.code_repo,) = params
        e, attr_inds = _dummy_expr_1d(self.code_repo)
        super().__init__(
            name, e, attr_inds, params, expected_param_types,
            env=env, debug=debug, priority=-1,
        )

    def test(self, time, negated=False, tol=None):
        if self.env is not None and hasattr(self.env, "code_state"):
            result = bool(self.env.code_state.get("compiles", False))
        else:
            result = False
        return (not result) if negated else result


class ReadyToValidate(ExprPredicate):
    """Planning aid indicating that a repair attempt exists.

    This predicate is intentionally not an execution-success predicate. It lets
    Fast Downward chain localize -> repair -> validate while CodeCompiles,
    AllTestsPass, and UserIntentSatisfied remain tied to observed execution.

    Priority: 10, so refinement does not treat this symbolic bookkeeping
    predicate as evidence that the repair really worked.
    """

    def __init__(self, name, params, expected_param_types,
                 env=None, sess=None, debug=False):
        (self.code_repo,) = params
        e, attr_inds = _dummy_expr_1d(self.code_repo)
        super().__init__(
            name, e, attr_inds, params, expected_param_types,
            env=env, debug=debug, priority=10,
        )

    def test(self, time, negated=False, tol=None):
        result = False
        if self.env is not None and hasattr(self.env, "code_state"):
            result = bool(self.env.code_state.get("ready_to_validate", False))

        if not result and self.env is not None:
            attempt_state = getattr(self.env, "attempt_state", None)
            sampled_patches = getattr(attempt_state, "sampled_patch_by_param", {}) or {}
            result = any(bool(patch) for patch in sampled_patches.values())

        return (not result) if negated else result


class TestPasses(ExprPredicate):
    """Check whether a specific test passes.

    The test identity comes from the Test parameter's name, which maps to
    a key in self.env.test_results (populated from SWE-bench
    FAIL_TO_PASS / PASS_TO_PASS test lists).

    Priority: 0 (checked after compilation).
    """

    def __init__(self, name, params, expected_param_types,
                 env=None, sess=None, debug=False):
        (self.test_obj,) = params
        e, attr_inds = _dummy_expr_1d(self.test_obj)
        super().__init__(
            name, e, attr_inds, params, expected_param_types,
            env=env, debug=debug, priority=0,
        )

    def test(self, time, negated=False, tol=None):
        if self.env is None or not hasattr(self.env, "test_results"):
            result = False
        else:
            test_name = getattr(self.env, "test_name_by_symbol", {}).get(
                self.test_obj.name, self.test_obj.name
            )
            validation = getattr(self.env, "code_state", {}).get(
                "validation_results", {}
            )
            if test_name in validation:
                result = bool(validation[test_name].get("passed", False))
            else:
                result = bool(self.env.test_results.get(test_name, False))

        return (not result) if negated else result


class AllTestsPass(ExprPredicate):
    """Check whether ALL target tests pass (both FAIL_TO_PASS and PASS_TO_PASS).

    Reads from self.env.test_results and checks every test in
    self.env.fail_to_pass_tests + self.env.pass_to_pass_tests.

    Priority: 0 (same level as individual test checks).
    """

    def __init__(self, name, params, expected_param_types,
                 env=None, sess=None, debug=False):
        (self.code_repo,) = params
        e, attr_inds = _dummy_expr_1d(self.code_repo)
        super().__init__(
            name, e, attr_inds, params, expected_param_types,
            env=env, debug=debug, priority=0,
        )

    def test(self, time, negated=False, tol=None):
        if self.env is None or not hasattr(self.env, "test_results"):
            result = False
        else:
            summary = getattr(self.env, "code_state", {}).get("validation_summary")
            if summary is not None:
                result = bool(summary.get("contract_passed", False))
            else:
                test_results = self.env.test_results
                all_tests = (
                    getattr(self.env, "fail_to_pass_tests", [])
                    + getattr(self.env, "pass_to_pass_tests", [])
                )
                if len(all_tests) == 0:
                    result = False
                else:
                    result = all(test_results.get(t, False) for t in all_tests)

        return (not result) if negated else result


# ===========================================================================
# Layer 2: Semantic predicate (expensive, checked last)
# ===========================================================================

class UserIntentSatisfied(ExprPredicate):
    """LLM-as-judge predicate: does the code satisfy the user's intent?

    Uses DeepEval's G-Eval metric to evaluate whether the code change
    addresses the user's original request (e.g. a SWE-bench issue
    description). Returns True if the G-Eval score >= threshold.

    The LLM judge provides both a score and an explanation, which is
    stored in self.last_reason for debugging/logging.

    This is the Theory-of-Mind predicate for the coding domain —
    analogous to CertainTargLoc in the nav2D belief domain. Where
    CertainTargLoc checks "do we know where the target is?", this
    checks "does the code do what the user wanted?"

    Belief integration (TOM):
      CertainTargLoc checks self.env.belief (particle spread).
      UserIntentSatisfied checks self.env.belief.is_certain() first.
      If belief is uncertain, returns False without calling the LLM
      (cheap short-circuit). If belief is certain, confirms with LLM
      and feeds score back into belief for future updates.

    Priority: 1 (checked last — most expensive).

    Requires: pip install deepeval
    """

    DEEPEVAL_THRESHOLD = 1.0

    def __init__(self, name, params, expected_param_types,
                 env=None, sess=None, debug=False):
        (self.code_repo,) = params
        e, attr_inds = _dummy_expr_1d(self.code_repo)
        super().__init__(
            name, e, attr_inds, params, expected_param_types,
            env=env, debug=debug, priority=1,
        )
        # Cache last evaluation results for debugging/logging
        self.last_score = None
        self.last_reason = None

        # Load DeepEval settings from domain config if available
        self._deepeval_config = None
        try:
            from opentamp.minimal_tamp.code_domain.domain_config import CodeDomainConfig
            cfg = CodeDomainConfig.load()
            self._deepeval_config = cfg.deepeval
            self.DEEPEVAL_THRESHOLD = cfg.deepeval.threshold
        except Exception:
            pass

    def test(self, time, negated=False, tol=None):
        if self.env is None:
            result = False
        elif getattr(self.env, "disable_intent_judge", False):
            result = self._tests_observed_passing()
            self.last_score = 1.0 if result else 0.0
            self.last_reason = "intent judge disabled; using observed test status"
        elif not hasattr(self.env, "user_request") or not self.env.user_request:
            result = False
        else:
            # Check belief first (cheap) — analogous to CertainTargLoc
            # checking particle spread before anything expensive.
            belief = getattr(self.env, "belief", None)
            if belief is not None and hasattr(belief, "is_certain"):
                if not belief.is_certain():
                    # Belief says we're NOT sure about intent yet —
                    # skip expensive LLM call.
                    self.last_score = 0.0
                    self.last_reason = "belief not certain"
                    result = False
                else:
                    # Belief says we're probably right — confirm with LLM
                    result = self._evaluate_with_deepeval()
                    # Feed LLM result back into belief for future updates
                    if belief is not None and hasattr(belief, "update_from_llm_feedback"):
                        belief.update_from_llm_feedback(
                            self.last_score, self.last_reason
                        )
            else:
                # No belief system — fall back to pure LLM evaluation
                result = self._evaluate_with_deepeval()

        return (not result) if negated else result

    def _tests_observed_passing(self):
        summary = getattr(self.env, "code_state", {}).get("validation_summary")
        if summary is not None:
            return bool(summary.get("contract_passed", False))
        test_results = getattr(self.env, "test_results", {}) or {}
        all_tests = (
            list(getattr(self.env, "fail_to_pass_tests", []) or [])
            + list(getattr(self.env, "pass_to_pass_tests", []) or [])
        )
        return bool(all_tests) and all(test_results.get(t, False) for t in all_tests)

    def _evaluate_with_deepeval(self):
        """Call DeepEval G-Eval to judge user intent satisfaction."""
        try:
            from deepeval.metrics import GEval
            from deepeval.test_case import LLMTestCase, LLMTestCaseParams
        except ImportError:
            print("[UserIntentSatisfied] deepeval not installed, returning False")
            self.last_score = 0.0
            self.last_reason = "deepeval not installed"
            return False

        # Set API key from config if available
        if self._deepeval_config is not None:
            api_key = self._deepeval_config.resolve_api_key()
            if api_key:
                os.environ.setdefault(self._deepeval_config.api_key_env_var, api_key)

        user_request = self.env.user_request
        code_diff = self.env.code_state.get("diff", "")
        test_output = self.env.code_state.get("test_output", "")

        # Build G-Eval metric with configured model
        geval_kwargs = {
            "name": "UserIntentSatisfied",
            "criteria": (
                "Determine whether the code change (actual output) satisfies "
                "the user's original request (input). Consider:\n"
                "1. Does the change address the core issue described?\n"
                "2. Is the fix correct and complete?\n"
                "3. Does it avoid introducing unrelated changes?\n"
                "4. Would a reasonable developer consider this issue resolved?"
            ),
            "evaluation_params": [
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
            ],
            "threshold": self.DEEPEVAL_THRESHOLD,
        }

        if self._deepeval_config is not None and self._deepeval_config.model:
            geval_kwargs["model"] = self._deepeval_config.model

        metric = GEval(**geval_kwargs)

        actual_output = code_diff if code_diff else "(no changes made)"
        if test_output:
            actual_output = (
                f"{actual_output}\n\n"
                f"Observed test output:\n{test_output}"
            )
        test_case = LLMTestCase(
            input=user_request,
            actual_output=actual_output,
        )

        try:
            metric.measure(test_case)
            self.last_score = metric.score
            self.last_reason = getattr(metric, "reason", None)
            return metric.score >= self.DEEPEVAL_THRESHOLD
        except Exception as exc:
            # Preserve exception type in last_reason so callers can distinguish
            # "intent not satisfied" (score < threshold) from "judge failed"
            # (API/credential/network error masquerading as low score).
            print(f"[UserIntentSatisfied] WARNING: DeepEval {type(exc).__name__}: {exc}")
            self.last_score = 0.0
            self.last_reason = f"{type(exc).__name__}: {exc}"
            return False
