"""Failure-recovery, env-step, and planner-generation tests."""

import os

import numpy as np

from opentamp.minimal_tamp.code_domain.tests.conftest import (
    MockAction,
    MockParam,
    MockPlan,
    REPO_ROOT,
)

def test_failure_and_replan():
    """modify_preds_from_failure penalizes top hypothesis and returns updated fail_info."""
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic, CodePlnCtx,
        IntentBelief, IntentHypothesis,
    )

    h1 = IntentHypothesis("Fix A", ["a.py"], "fix_logic", 0.7)
    h2 = IntentHypothesis("Fix B", ["b.py"], "fix_import", 0.3)
    belief = IntentBelief([h1, h2])
    pln_ctx = CodePlnCtx(user_request="Fix the bug", belief=belief)

    logic = CodeCustomPlanLogic()
    plan = MockPlan("validate")
    plan.actions = [MockAction("validate")]

    old_top = belief.top_hypothesis()
    assert old_top is h1

    # Simulate validation failure
    fail_info = []
    logic.modify_preds_from_failure(fail_info, pln_ctx, plan, 0)

    # h1 should be penalized, h2 boosted
    assert h2.confidence > h1.confidence


# ===================================================================
# Full mock pipeline
# ===================================================================

def test_full_mock_pipeline():
    """Full pipeline: create task -> env -> plan logic -> controls -> execute."""
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    # 1. Create task
    task = make_mock_task(
        fail_to_pass=["test_bug"],
        pass_to_pass=["test_ok"],
    )

    # 2. Create env and reset
    env = CodeEnv(task=task)
    obs, info = env.reset()
    assert info["task_id"] == task.instance_id

    # 3. Create plan logic and context
    logic = CodeCustomPlanLogic()
    pln_ctx = logic.get_plan_ctx(env)
    assert pln_ctx.user_request == task.user_request
    assert pln_ctx.belief is not None

    # 4. Simulate localize action controls
    plan = MockPlan("localize", user_request=task.user_request)
    controls = logic.get_controls_from_action(plan, 0)
    for ctrl in controls:
        obs, r, done, trunc, step_info = env.step(ctrl)

    # File should be selected
    assert len(env.code_state["files"]) > 0

    # 5. Simulate repair action controls
    plan = MockPlan("repair")
    controls = logic.get_controls_from_action(plan, 0)
    for ctrl in controls:
        obs, r, done, trunc, step_info = env.step(ctrl)

    assert env.code_state["compiles"] is True

    # 6. Simulate validate action controls
    plan = MockPlan("validate", f2p=["test_bug"], p2p=["test_ok"])
    controls = logic.get_controls_from_action(plan, 0)
    for ctrl in controls:
        obs, r, done, trunc, step_info = env.step(ctrl)

    # After mock test execution, all tests should pass
    assert env.is_success()


# ===================================================================
# env_step / env_step_rollout
# ===================================================================

def test_env_step_updates_code_state():
    """env_step() updates symbolic state without inventing compile success."""
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic, CodePlnCtx,
        IntentBelief, IntentHypothesis,
    )

    logic = CodeCustomPlanLogic()
    pln_ctx = CodePlnCtx(
        user_request="Fix the bug",
        fail_to_pass_tests=["test_a"],
        pass_to_pass_tests=["test_b"],
        belief=IntentBelief([IntentHypothesis("fix", ["target.py"], "fix_logic")]),
    )

    # After localize: target file should be marked as existing
    file_param = MockParam("File", name="target.py")
    localize_action = MockAction("localize", params=[MockParam("CodeRepo", "code_repo"), file_param])
    plan_loc = MockPlan("localize")
    plan_loc.actions = [localize_action]

    logic.env_step(pln_ctx, plan_loc, 0)
    assert pln_ctx.code_state["files"]["target.py"]["exists"] is True

    # Without an attached env, repair cannot prove compile success.
    repair_action = MockAction("repair", params=[MockParam("CodeRepo", "code_repo")])
    plan_rep = MockPlan("repair")
    plan_rep.actions = [repair_action]

    assert pln_ctx.code_state["compiles"] is False
    logic.env_step(pln_ctx, plan_rep, 0)
    assert pln_ctx.code_state["compiles"] is False

    # After validate: all test_results should be True
    validate_action = MockAction("validate", params=[MockParam("CodeRepo", "code_repo")])
    plan_val = MockPlan("validate")
    plan_val.actions = [validate_action]

    assert pln_ctx.test_results.get("test_a", False) is False
    logic.env_step(pln_ctx, plan_val, 0)
    assert pln_ctx.test_results["test_a"] is True
    assert pln_ctx.test_results["test_b"] is True


def test_env_step_works_without_belief():
    """env_step() updates code_state even when belief is None."""
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic, CodePlnCtx

    logic = CodeCustomPlanLogic()
    pln_ctx = CodePlnCtx(user_request="Fix bug", belief=None)

    file_param = MockParam("File", name="utils.py")
    action = MockAction("localize", params=[MockParam("CodeRepo", "repo"), file_param])
    plan = MockPlan("localize")
    plan.actions = [action]

    logic.env_step(pln_ctx, plan, 0)
    assert pln_ctx.code_state["files"]["utils.py"]["exists"] is True


def test_env_step_rollout_syncs_from_observation():
    """env_step_rollout() decodes observation vector to update pln_ctx."""
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic, CodePlnCtx,
        IntentBelief, IntentHypothesis,
    )
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv

    logic = CodeCustomPlanLogic()
    pln_ctx = CodePlnCtx(
        user_request="Fix the bug",
        fail_to_pass_tests=["test_a", "test_b"],
        pass_to_pass_tests=["test_c"],
        code_state={"files": {"alpha.py": {"exists": False, "content": ""}}, "compiles": False},
        belief=IntentBelief([IntentHypothesis("fix", ["alpha.py"], "fix_logic")]),
    )

    # Build a fake observation vector matching CodeEnv layout
    obs = np.zeros(CodeEnv.MAX_FILES + 1 + CodeEnv.MAX_TESTS + 1, dtype=np.float32)
    obs[0] = 1.0   # alpha.py exists (only file, so index 0)
    obs[20] = 1.0   # compiles = True
    obs[21] = 1.0   # test_a passes
    obs[22] = 0.0   # test_b fails
    obs[23] = 1.0   # test_c passes

    validate_action = MockAction("validate", params=[MockParam("CodeRepo", "code_repo")])
    plan = MockPlan("validate")
    plan.actions = [validate_action]

    result = logic.env_step_rollout(pln_ctx, plan, 0, [obs])

    assert result.code_state["files"]["alpha.py"]["exists"] is True
    assert result.code_state["compiles"] is True
    assert result.test_results["test_a"] is True
    assert result.test_results["test_b"] is False
    assert result.test_results["test_c"] is True


def test_fixed_sequence_plan_generation():
    """FixedSequencePlannerStrategy materializes the code plan without FD."""
    domain_file = os.path.join(REPO_ROOT, "opentamp", "minimal_tamp", "code_domain", "code_meta.json")
    acts_file = os.path.join(REPO_ROOT, "opentamp", "minimal_tamp", "code_domain", "code_acts.json")
    prob_file = os.path.join(REPO_ROOT, "opentamp", "minimal_tamp", "code_domain", "code_prob.json")

    from opentamp.minimal_tamp.backtrack_plan_recursive import read_plan_from_files
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic, CodePlnCtx
    from opentamp.minimal_tamp.core.planner_strategy import FixedSequencePlannerStrategy

    logic = CodeCustomPlanLogic()
    pln_ctx = CodePlnCtx(user_request="Fix the bug")
    ot_objs = read_plan_from_files(domain_file, acts_file, prob_file, logic, pln_ctx)

    planner = FixedSequencePlannerStrategy([
        {"name": "localize", "args": ["code_repo", "target_file"]},
        {"name": "repair", "args": ["code_repo", "target_file", "patch0"]},
        {"name": "validate", "args": ["code_repo"]},
    ])
    plan = planner.plan(ot_objs)

    assert plan is not None
    assert [a.name for a in plan.actions] == ["localize", "repair", "validate"]
    assert [g.name for g in plan.actions[0].param_groups] == ["file_group"]
    assert [g.name for g in plan.actions[1].param_groups] == ["patch_group"]
    assert [g.name for g in plan.actions[2].param_groups] == ["noop_group"]

    prefix = plan.prefix(plan.actions[1].active_timesteps[1])
    revised_plan = planner.plan(ot_objs, prefix=prefix, start_act=1)
    assert [a.name for a in revised_plan.actions] == ["localize", "repair", "validate"]
    assert revised_plan.plan_str[:len(prefix)] == prefix


def test_symbolic_plan_generation():
    """Fast Downward produces a valid localize->repair->validate plan.

    Requires Fast Downward to be built; skipped otherwise.
    """
    fd_path = os.path.join(REPO_ROOT, "opentamp", "task_planners", "downward", "fast-downward.py")
    if not os.path.isfile(fd_path):
        import pytest
        pytest.skip("Fast Downward not built")

    domain_file = os.path.join(REPO_ROOT, "opentamp", "minimal_tamp", "code_domain", "code_meta.json")
    acts_file = os.path.join(REPO_ROOT, "opentamp", "minimal_tamp", "code_domain", "code_acts.json")
    prob_file = os.path.join(REPO_ROOT, "opentamp", "minimal_tamp", "code_domain", "code_prob.json")

    from opentamp.minimal_tamp.backtrack_plan_recursive import read_plan_from_files, FDPlanner
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic, CodePlnCtx

    logic = CodeCustomPlanLogic()
    pln_ctx = CodePlnCtx(user_request="Fix the bug")
    ot_objs = read_plan_from_files(domain_file, acts_file, prob_file, logic, pln_ctx)

    plan = FDPlanner().plan(ot_objs)
    assert plan is not None
    assert [a.name for a in plan.actions] == ["localize", "repair", "validate"]
