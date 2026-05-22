"""Registry, belief, predicate, and problem-population tests."""

from opentamp.minimal_tamp.code_domain.tests.conftest import MockAction, MockParam, MockPlan

def test_experiment_suite_loads():
    """code_plan_suite.get_suite() returns a valid suite."""
    from opentamp.minimal_tamp.experiments.code_plan_suite import get_suite

    suite = get_suite()
    assert suite.name == "code_plan_suite"
    configs = suite.configs if hasattr(suite, "configs") else suite.experiments
    assert len(configs) >= 1
    cfg = configs[0]
    assert cfg.planning.planner_strategy == "fixed_sequence"
    assert cfg.env.task_loader_type == "code_swebench"
    assert cfg.env.dataset_name == "mock"
    assert cfg.env.dataset_limit == 5
    assert [a["name"] for a in cfg.planning.fixed_action_sequence] == [
        "localize", "repair", "validate"
    ]


# ===================================================================
# Step 6: Registry wiring
# ===================================================================

def test_registry_code_entries():
    """All 4 code domain registries are wired."""
    from opentamp.minimal_tamp.core.env_registry import (
        ENV_REGISTRY, PLAN_LOGIC_REGISTRY,
        ROLLOUT_LOGIC_REGISTRY, PLAN_CONTEXT_REGISTRY,
    )

    assert "code" in ENV_REGISTRY
    assert "code" in PLAN_LOGIC_REGISTRY
    assert "code" in ROLLOUT_LOGIC_REGISTRY
    assert "code" in PLAN_CONTEXT_REGISTRY


def test_registry_load_code_env():
    """Registry can load CodeEnv class."""
    from opentamp.minimal_tamp.core.env_registry import load_env_class

    cls = load_env_class("code")
    assert cls.__name__ == "CodeEnv"


def test_registry_load_code_plan_logic():
    """Registry can load CodeCustomPlanLogic class."""
    from opentamp.minimal_tamp.core.env_registry import load_plan_logic_class

    cls = load_plan_logic_class("code")
    assert cls.__name__ == "CodeCustomPlanLogic"


def test_registry_load_code_rollout_logic():
    """Registry can load CodeCustomRolloutLogic class."""
    from opentamp.minimal_tamp.core.env_registry import load_rollout_logic_class

    cls = load_rollout_logic_class("code")
    assert cls.__name__ == "CodeCustomRolloutLogic"


# ===================================================================
# Belief system integration
# ===================================================================

def test_belief_updates_during_plan_steps():
    """IntentBelief updates correctly across a localize->repair->validate cycle."""
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic, CodePlnCtx,
        IntentBelief, IntentHypothesis,
    )

    h1 = IntentHypothesis("Fix logic bug", ["utils.py"], "fix_logic", 0.6)
    h2 = IntentHypothesis("Fix import", ["imports.py"], "fix_import", 0.4)
    belief = IntentBelief([h1, h2])
    pln_ctx = CodePlnCtx(
        user_request="Fix the bug",
        belief=belief,
        code_state={"files": {"utils.py": {"exists": True}}, "compiles": False},
    )

    logic = CodeCustomPlanLogic()

    # After localize: utils.py found, h1 boosted (its target_files overlap)
    plan_loc = MockPlan("localize")
    plan_loc.actions = [MockAction("localize")]
    logic.env_step(pln_ctx, plan_loc, 0)
    assert h1.confidence > h2.confidence

    # After repair: code compiles, both boosted equally
    pln_ctx.code_state["compiles"] = True
    plan_rep = MockPlan("repair")
    plan_rep.actions = [MockAction("repair")]
    logic.env_step(pln_ctx, plan_rep, 0)

    # After validate: test passes, both updated
    pln_ctx.test_results = {"test_a": True}
    plan_val = MockPlan("validate")
    plan_val.actions = [MockAction("validate")]
    logic.env_step(pln_ctx, plan_val, 0)

    assert belief.is_certain() or len(belief.update_history) > 0


def test_predicate_checking_with_env():
    """Predicates evaluate correctly against CodeEnv state."""
    from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
    from opentamp.minimal_tamp.code_domain.swebench_loader import make_mock_task

    task = make_mock_task()
    env = CodeEnv(task=task)
    env.reset()

    # Before any action: no files, no compile
    assert not env.code_state.get("compiles", False)
    assert len(env.code_state.get("files", {})) == 0

    # After select_file
    env.step({"op": "select_file", "params": {"file": "utils.py"}})
    assert env.code_state["files"]["utils.py"]["exists"] is True

    # After apply_patch (mock succeeds)
    env.step({"op": "apply_patch", "params": {}})
    assert env.code_state["compiles"] is True

    # After run_tests (mock flips fail_to_pass)
    env.step({"op": "run_tests", "params": {"tests": task.fail_to_pass_tests}})
    for t in task.fail_to_pass_tests:
        assert env.test_results[t] is True


def test_code_compiles_ignores_attempt_patch_until_env_observes():
    """Sampler patch output alone must not satisfy CodeCompiles."""
    from opentamp.minimal_tamp.code_domain.code_predicates import CodeCompiles
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    ctx = CodePlnCtx()
    ctx.attempt_state.record_patch("patch0", "--- sampled patch ---")

    pred = CodeCompiles(
        name="code_compiles",
        params=[MockParam("CodeRepo", name="code_repo")],
        expected_param_types=["CodeRepo"],
        env=ctx,
    )

    assert pred.test(0) is False

    ctx.code_state["compile_observed"] = True
    ctx.code_state["compiles"] = False
    assert pred.test(0) is False

    ctx.code_state["compiles"] = True
    assert pred.test(0) is True


def test_user_intent_satisfied_judge_off_uses_observed_tests():
    """Judge-off ablation must still require actual test success."""
    from opentamp.minimal_tamp.code_domain.code_predicates import UserIntentSatisfied
    from opentamp.minimal_tamp.code_domain.plan_logic import CodePlnCtx

    ctx = CodePlnCtx(
        user_request="Fix the bug",
        test_results={"test_bug": True},
        fail_to_pass_tests=["test_bug"],
    )
    ctx.disable_intent_judge = True
    pred = UserIntentSatisfied(
        name="intent_satisfied",
        params=[MockParam("CodeRepo", name="code_repo")],
        expected_param_types=["CodeRepo"],
        env=ctx,
    )

    assert pred.test(0) is True
    ctx.test_results["test_bug"] = False
    assert pred.test(0) is False


def test_populate_problem_file_sanitizes_test_object_names():
    """Raw pytest ids with spaces/parens need PDDL-safe Test symbols."""
    from opentamp.minimal_tamp.code_domain.code_predicates import TestPasses
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodeCustomPlanLogic,
        CodePlnCtx,
    )

    raw_test = "test_path (model_fields.tests.TestFilePath)"
    ctx = CodePlnCtx(
        fail_to_pass_tests=[raw_test],
        test_results={raw_test: True},
    )
    problem = {"init_objs": [], "init_preds": []}

    CodeCustomPlanLogic().populate_problem_file(problem, ctx)

    test_objs = [obj for obj in problem["init_objs"] if obj["type"] == "Test"]
    assert len(test_objs) == 1
    symbol = test_objs[0]["name"]
    assert " " not in symbol
    assert "(" not in symbol
    assert ")" not in symbol
    assert ctx.test_name_by_symbol[symbol] == raw_test
    assert problem["init_preds"] == [{"type": "TestPasses", "args": [symbol]}]

    pred = TestPasses(
        name="test_passes",
        params=[MockParam("Test", name=symbol)],
        expected_param_types=["Test"],
        env=ctx,
    )
    assert pred.test(0) is True
