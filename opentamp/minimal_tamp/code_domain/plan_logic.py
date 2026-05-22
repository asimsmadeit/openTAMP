"""
Planning logic for the coding agent domain.

CodePlnCtx holds the planning state:
  - user_request: natural language issue description (from SWE-bench)
  - code_state: dict with files, diffs, compilation status, test output
  - test_results: dict of test_name -> bool (pass/fail)
  - fail_to_pass_tests: list of test names that must flip to passing
  - pass_to_pass_tests: list of test names that must stay passing
  - belief: IntentBelief tracking hypotheses about user intent (TOM)

CodeCustomPlanLogic translates between the planner's symbolic world
and the actual code state, following the same pattern as
Nav2DBeliefCustomPlanLogic.

Theory of Mind (TOM):
  Nav2D uses a particle filter over target location (5000 particles).
  Code domain uses IntentBelief over user intent (structured hypotheses).
  Both answer: "what does the agent believe about unobservable state?"
  Nav2D: "where is the target?" Code: "what does the user want?"
"""

import numpy as np

from opentamp.minimal_tamp.custom_plan_logic import AbstractCustomPlanLogic
from opentamp.minimal_tamp.code_domain.attempt_state import CodeAttemptState
from opentamp.minimal_tamp.code_domain.belief import IntentBelief, IntentHypothesis
from opentamp.minimal_tamp.code_domain.constants import (
    ACTION_LOCALIZE, ACTION_REPAIR, ACTION_VALIDATE,
)
from opentamp.minimal_tamp.code_domain.planning_context import (
    CodePlnCtx,
    get_plan_ctx,
    test_symbol,
    _test_symbol,
)
from opentamp.minimal_tamp.code_domain.plan_trace import record_trace_event


__all__ = [
    "IntentHypothesis",
    "IntentBelief",
    "CodePlnCtx",
    "get_plan_ctx",
    "test_symbol",
    "_test_symbol",
    "CodeCustomPlanLogic",
]


# ===========================================================================
# Custom Plan Logic
# ===========================================================================

class CodeCustomPlanLogic(AbstractCustomPlanLogic):
    """Domain-specific planning logic for the coding agent.

    Follows the same interface as Nav2DBeliefCustomPlanLogic:
      - get_plan_ctx(): create planning context from env
      - populate_problem_file(): inject current code state into problem
      - env_step(): update state after action refinement
      - modify_preds_from_failure(): handle test failures for replanning
      - get_controls_from_action(): convert plan to executable actions
    """

    def __init__(self):
        super().__init__()

    def get_plan_ctx(self, env, trajectory=None, model_save_path=None,
                     acts=None, config=None, model_locks=None):
        return get_plan_ctx(env, trajectory, model_save_path,
                            acts, config, model_locks)

    def populate_problem_file(self, problem_file, pln_ctx):
        """Inject current code state into the problem file.

        Dynamically adds Test objects from SWE-bench task definition
        (FAIL_TO_PASS and PASS_TO_PASS) and sets initial predicates
        based on current test results.

        If belief is available, also adds File objects from the top
        hypothesis's target_files list.

        Analogous to how nav2D belief adds Room/Door objects and
        RobotInRoom/TargetInRoom predicates dynamically.
        """
        init_objs = problem_file.get("init_objs", [])
        init_preds = problem_file.get("init_preds", [])

        # Add Test objects for each SWE-bench test
        existing_names = {obj["name"] for obj in init_objs}
        all_tests = pln_ctx.fail_to_pass_tests + pln_ctx.pass_to_pass_tests

        for idx, test_name in enumerate(all_tests):
            test_symbol = _test_symbol(pln_ctx, test_name, idx)
            if test_symbol not in existing_names:
                init_objs.append({
                    "name": test_symbol,
                    "type": "Test",
                    "value": [0],
                })

        # If belief available, add File objects from top hypothesis
        if pln_ctx.belief is not None:
            top = pln_ctx.belief.top_hypothesis()
            if top:
                existing_names = {obj["name"] for obj in init_objs}
                for fname in top.target_files:
                    if fname not in existing_names:
                        init_objs.append({
                            "name": fname,
                            "type": "File",
                            "value": [0],
                        })

        # Set TestPasses predicates for currently passing tests
        for idx, (test_name, passes) in enumerate(pln_ctx.test_results.items()):
            if passes:
                test_symbol = _test_symbol(pln_ctx, test_name, idx)
                init_preds.append({
                    "type": "TestPasses",
                    "args": [test_symbol],
                })

        # Set CodeCompiles if repo compiles
        if pln_ctx.code_state.get("compiles", False):
            init_preds.append({
                "type": "CodeCompiles",
                "args": ["code_repo"],
            })

        # Set FileExists for known files
        existing_names = {obj["name"] for obj in init_objs}
        for fname, finfo in pln_ctx.code_state.get("files", {}).items():
            if finfo.get("exists", False) and fname in existing_names:
                init_preds.append({
                    "type": "FileExists",
                    "args": [fname],
                })

        problem_file["init_objs"] = init_objs
        problem_file["init_preds"] = init_preds

    def env_step(self, pln_ctx, plan, a_num):
        """Update planning context from OBSERVED action outcomes.

        After refinement has filled action params (via samplers), this method
        executes the action in the environment (if one is attached to pln_ctx)
        and mirrors the real post-action state back into pln_ctx.code_state /
        test_results. Belief updates then operate on real evidence, not
        predicted evidence.

        Sampler output is read from pln_ctx.attempt_state, which is shared
        across copied planning contexts during one planner run.

        If pln_ctx has no env attached (e.g. unit tests), this method still
        does a best-effort symbolic update for downstream predicate checks,
        falling back to the old optimistic path to keep tests deterministic.
        """
        from opentamp.minimal_tamp.code_domain import code_samplers

        action = plan.actions[a_num]
        action_name = action.name
        env = getattr(pln_ctx, "env", None)

        # --- Phase 1: execute in env (observation) or fall back to symbolic ---
        if env is not None:
            params = self._build_env_params_from_samplers(
                pln_ctx, action, action_name, code_samplers,
            )
            env.step({"action_name": action_name, "params": params})
            if action_name == ACTION_REPAIR:
                env.code_state["ready_to_validate"] = True
            # Mirror observed state back into pln_ctx
            pln_ctx.code_state = dict(env.code_state)
            pln_ctx.test_results = dict(env.test_results)
        else:
            self._symbolic_state_update(pln_ctx, action, action_name, code_samplers)

        # --- Phase 2: Belief update (operates on observed state) ---
        if pln_ctx.belief is not None:
            if action_name == ACTION_VALIDATE:
                pln_ctx.belief.update_from_test_results(
                    pln_ctx.test_results, pln_ctx.code_state
                )

            elif action_name == ACTION_REPAIR:
                if pln_ctx.code_state.get("compiles", False):
                    for h in pln_ctx.belief.hypotheses:
                        h.confidence *= 1.1
                else:
                    top = pln_ctx.belief.top_hypothesis()
                    if top:
                        top.confidence *= 0.7
                pln_ctx.belief._normalize()

            elif action_name == ACTION_LOCALIZE:
                found_files = set(
                    fname for fname, info
                    in pln_ctx.code_state.get("files", {}).items()
                    if info.get("exists", False)
                )
                for h in pln_ctx.belief.hypotheses:
                    overlap = set(h.target_files) & found_files
                    if overlap:
                        h.confidence *= 1.2
                    else:
                        h.confidence *= 0.8
                pln_ctx.belief._normalize()

        record_trace_event(pln_ctx, plan, a_num, action_name, env=env)

        return pln_ctx

    def env_step_rollout(self, pln_ctx, plan, act_idx, states_visited, env=None):
        """Update planning context after rollout step from real execution.

        Decodes the observation vector from states_visited[-1] to sync
        pln_ctx with actual CodeEnv state. This follows the nav2D
        pattern where env_step_rollout reads robot position from the
        state vector to update pln_ctx.state.

        Observation vector layout (from CodeEnv._update_state_vector):
            [0:MAX_FILES]                       = file exists flags
            [MAX_FILES]                         = compiles flag
            [MAX_FILES+1:MAX_FILES+1+MAX_TESTS] = test pass flags
            [MAX_FILES+1+MAX_TESTS]             = belief certainty

        Three phases:
          1. Ensure pln_ctx has file keys for the current action
          2. Decode real state from observation vector
          3. Update belief from real results
        """
        from opentamp.minimal_tamp.code_domain.code_env import CodeEnv

        # Framework now passes the live env on the rollout path (post-merge
        # 2025-11). When available, mirror its real code_state and test
        # outcomes directly — they're authoritative compared to the
        # observation-vector decode below, which is a lossy projection.
        if env is not None:
            if hasattr(env, "code_state"):
                pln_ctx.code_state = dict(env.code_state)
            if hasattr(env, "test_results"):
                pln_ctx.test_results = dict(env.test_results)

        if not states_visited:
            return pln_ctx

        action = plan.actions[act_idx]
        action_name = action.name
        last_state = np.asarray(states_visited[-1], dtype=np.float32)

        # --- Phase 1: Ensure pln_ctx has the right keys ---
        if action_name == ACTION_LOCALIZE:
            for p in action.params:
                if hasattr(p, "get_type") and p.get_type() == "File":
                    pln_ctx.code_state.setdefault("files", {}).setdefault(
                        p.name, {"exists": False, "content": ""}
                    )
                    break

        # --- Phase 2: Decode real state from observation vector ---
        # Compiles flag
        compiles_idx = CodeEnv.MAX_FILES
        if len(last_state) > compiles_idx:
            pln_ctx.code_state["compiles"] = bool(last_state[compiles_idx] > 0.5)

        # File exists flags
        file_names = sorted(
            pln_ctx.code_state.get("files", {}).keys()
        )[:CodeEnv.MAX_FILES]
        for i, fname in enumerate(file_names):
            if i < len(last_state):
                pln_ctx.code_state["files"][fname]["exists"] = bool(
                    last_state[i] > 0.5
                )

        # Test pass flags
        test_offset = CodeEnv.MAX_FILES + 1
        all_test_names = (
            getattr(pln_ctx, "fail_to_pass_tests", [])
            + getattr(pln_ctx, "pass_to_pass_tests", [])
        )[:CodeEnv.MAX_TESTS]
        for i, tname in enumerate(all_test_names):
            idx = test_offset + i
            if idx < len(last_state):
                pln_ctx.test_results[tname] = bool(last_state[idx] > 0.5)

        # --- Phase 3: Belief update from real results ---
        if pln_ctx.belief is not None:
            if action_name == ACTION_VALIDATE:
                pln_ctx.belief.update_from_test_results(
                    pln_ctx.test_results, pln_ctx.code_state
                )
            elif action_name == ACTION_REPAIR:
                if pln_ctx.code_state.get("compiles", False):
                    for h in pln_ctx.belief.hypotheses:
                        h.confidence *= 1.1
                else:
                    top = pln_ctx.belief.top_hypothesis()
                    if top:
                        top.confidence *= 0.7
                pln_ctx.belief._normalize()
            elif action_name == ACTION_LOCALIZE:
                found_files = set(
                    fname for fname, info
                    in pln_ctx.code_state.get("files", {}).items()
                    if info.get("exists", False)
                )
                for h in pln_ctx.belief.hypotheses:
                    overlap = set(h.target_files) & found_files
                    if overlap:
                        h.confidence *= 1.2
                    else:
                        h.confidence *= 0.8
                pln_ctx.belief._normalize()

        return pln_ctx

    def modify_preds_from_failure(self, fail_info, pln_ctx, plan, a_num, env=None):
        """Handle planning failure by updating belief + resetting sampler state.

        Mirrors Nav2DBeliefCustomPlanLogic.modify_preds_from_failure():
          - Nav2D: recomputes ml_targ from belief, swaps TargetInRoom preds
            so the next plan attempt targets a different room.
          - Code: penalizes the current hypothesis, boosts alternatives, and
            clears current attempt outputs so the next localize_sampler call asks
            the LLM again (now influenced by shifted belief) instead of
            reusing the previously-picked file/patch.

        The predicate-redirect block remains: if a new hypothesis dominates
        and names a different target file, we swap FileExists predicates so
        the replanner re-localizes.
        """
        if pln_ctx.belief is None or not pln_ctx.belief.hypotheses:
            return fail_info

        action = plan.actions[a_num]
        action_name = action.name

        if action_name == ACTION_VALIDATE:
            # Validation failed — penalize current top, boost alternatives.
            top = pln_ctx.belief.top_hypothesis()
            if top:
                top.confidence *= 0.5
                for h in pln_ctx.belief.hypotheses:
                    if h is not top:
                        h.confidence *= 1.3
                pln_ctx.belief._normalize()

            # Force the next localize/repair to re-query with shifted belief,
            # while preserving rejected files and patches as retry memory.
            attempt_state = self._get_attempt_state(pln_ctx)
            attempt_state.clear_filenames()
            attempt_state.clear_patches()

            # If a different hypothesis is now dominant and names a different
            # target file, redirect the FileExists predicate to it.
            new_top = pln_ctx.belief.top_hypothesis()
            if new_top and new_top.target_files:
                target_file_name = new_top.target_files[0]
                if target_file_name in plan.params:
                    fail_info = [
                        p for p in fail_info
                        if p["pred"].get_type() != "FileExists"
                    ]
                    file_exists_schema = plan.domain.pred_schemas.get("FileExists")
                    if file_exists_schema and target_file_name in plan.params:
                        pred = file_exists_schema.pred_class(
                            name="file_exists_redirect",
                            params=[plan.params[target_file_name]],
                            expected_param_types=file_exists_schema.expected_params,
                            env=pln_ctx,
                        )
                        fail_info.append({
                            "pred": pred,
                            "negated": False,
                            "active_timesteps": (a_num, a_num),
                            "hl_info": "hl_state",
                        })

        elif action_name == ACTION_REPAIR:
            # Repair failed (compilation error). Penalize top hypothesis and
            # clear the current patch so the next repair_sampler call regenerates.
            top = pln_ctx.belief.top_hypothesis()
            if top:
                top.confidence *= 0.6
                pln_ctx.belief._normalize()
            self._get_attempt_state(pln_ctx).clear_patches()

        return fail_info

    def get_controls_from_action(self, plan, act_idx, custom_rollout_logic=None):
        """Convert a planned action to a list of CodeEnv-compatible operations.

        Each operation is a dict: {"op": str, "params": dict}
        The CodeEnv.step() method dispatches on the "op" key.

        Action -> Operations mapping:
            localize -> [search_codebase, select_file]
            repair   -> [generate_patch, apply_patch, check_syntax]
            validate -> [run_tests(fail_to_pass), run_tests(pass_to_pass), evaluate_intent]
        """
        action = plan.actions[act_idx]
        action_name = action.name
        controls = []

        if action_name == ACTION_LOCALIZE:
            target_file = self._find_file_param(plan)
            selected_file = self._sampled_file_for_param(plan, target_file)
            controls = [
                {"op": "search_codebase", "params": {"query": self._get_user_request(plan)}},
                {"op": "select_file", "params": {"file": selected_file or target_file or "unknown"}},
            ]

        elif action_name == ACTION_REPAIR:
            target_file = self._find_file_param(plan)
            selected_file = self._sampled_file_for_param(plan, target_file)
            patch = self._sampled_patch_for_action(plan, action)
            controls = [
                {
                    "op": "generate_patch",
                    "params": {
                        "file": selected_file or target_file or "unknown",
                        "patch": patch or "",
                    },
                },
                {"op": "apply_patch", "params": {"patch": patch or ""}},
                {"op": "check_syntax", "params": {}},
            ]

        elif action_name == ACTION_VALIDATE:
            pln_ctx = getattr(plan, "_pln_ctx", None)
            f2p = getattr(pln_ctx, "fail_to_pass_tests", []) if pln_ctx else []
            p2p = getattr(pln_ctx, "pass_to_pass_tests", []) if pln_ctx else []
            controls = [
                {"op": "run_tests", "params": {"tests": f2p}},
                {"op": "run_tests", "params": {"tests": p2p}},
                {"op": "evaluate_intent", "params": {}},
            ]

        return controls

    def _find_file_param(self, plan):
        """Extract the File-typed parameter name from plan params."""
        for pname, param in plan.params.items():
            if hasattr(param, "get_type") and param.get_type() == "File":
                return pname
        return None

    def _get_user_request(self, plan):
        """Extract user_request from plan context."""
        pln_ctx = getattr(plan, "_pln_ctx", None)
        if pln_ctx and hasattr(pln_ctx, "user_request"):
            return pln_ctx.user_request
        return ""

    def _sampled_file_for_param(self, plan, param_name):
        pln_ctx = getattr(plan, "_pln_ctx", None)
        attempt_state = getattr(pln_ctx, "attempt_state", None)
        if attempt_state is None or not param_name:
            return None
        return attempt_state.get_filename(param_name)

    def _sampled_patch_for_action(self, plan, action):
        pln_ctx = getattr(plan, "_pln_ctx", None)
        attempt_state = getattr(pln_ctx, "attempt_state", None)
        if attempt_state is None:
            return None
        for p in action.params:
            ptype = p.get_type() if hasattr(p, "get_type") else getattr(p, "_type", None)
            if ptype == "Patch":
                return attempt_state.get_patch(p.name)
        return None

    def _build_env_params_from_samplers(self, pln_ctx, action, action_name, samplers_module):
        """Translate sampler-cached values into kwargs for CodeEnv.step.

        Passes BOTH the real filename (for Docker) and the symbolic param name
        (so predicates that key on param.name can look up the file).
        """
        params = {}
        if action_name == ACTION_LOCALIZE:
            for p in action.params:
                ptype = p.get_type() if hasattr(p, "get_type") else getattr(p, "_type", None)
                if ptype == "File":
                    fname = samplers_module.get_sampled_filename(p.name, pln_ctx)
                    if fname:
                        params["file_name"] = fname
                    params["symbolic_name"] = p.name
                    break
        elif action_name == ACTION_REPAIR:
            for p in action.params:
                ptype = p.get_type() if hasattr(p, "get_type") else getattr(p, "_type", None)
                if ptype == "Patch":
                    patch = samplers_module.get_sampled_patch(p.name, pln_ctx)
                    if patch:
                        params["patch"] = patch
                    break
        return params

    def _symbolic_state_update(self, pln_ctx, action, action_name, samplers_module):
        """Fallback when no env is attached: update pln_ctx symbolically.

        Uses sampler output when available; falls back to the legacy
        optimistic behavior for unit tests that don't exercise a real env.
        """
        if action_name == ACTION_LOCALIZE:
            for p in action.params:
                ptype = p.get_type() if hasattr(p, "get_type") else getattr(p, "_type", None)
                if ptype == "File":
                    fname = samplers_module.get_sampled_filename(p.name, pln_ctx) or p.name
                    pln_ctx.code_state.setdefault("files", {})[fname] = {
                        "exists": True, "content": "",
                    }
                    break
        elif action_name == ACTION_REPAIR:
            # Without an env, repair has not actually executed. Keep compiles
            # false unless an attached CodeEnv/DockerRunner observes success.
            pln_ctx.code_state["ready_to_validate"] = True
            for p in action.params:
                ptype = p.get_type() if hasattr(p, "get_type") else getattr(p, "_type", None)
                if ptype == "Patch":
                    patch = samplers_module.get_sampled_patch(p.name, pln_ctx)
                    if patch:
                        pln_ctx.code_state["diff"] = patch
                    break
        elif action_name == ACTION_VALIDATE:
            for t in pln_ctx.fail_to_pass_tests + pln_ctx.pass_to_pass_tests:
                pln_ctx.test_results[t] = True

    def _get_attempt_state(self, pln_ctx):
        attempt_state = getattr(pln_ctx, "attempt_state", None)
        if attempt_state is None:
            attempt_state = CodeAttemptState()
            pln_ctx.attempt_state = attempt_state
        return attempt_state
