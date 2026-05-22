"""Deterministic failure-recovery scenarios for the code domain.

These tests exercise the planner loop contract in mock mode:
sampler choice -> observed failure -> failure hook -> changed retry input.
"""

import copy
from unittest.mock import MagicMock


class _Param:
    def __init__(self, name, ptype):
        self.name = name
        self._type = ptype
        self.attrs = ("name", "_type", "value")
        self.value = None

    def get_type(self):
        return self._type

    def is_symbol(self):
        return True


class _Action:
    def __init__(self, name, params):
        self.name = name
        self.params = [_Param(param_name, ptype) for param_name, ptype in params]
        self.active_timesteps = (0, 2)


class _Plan:
    def __init__(self, action_name, params=None, plan_params=None):
        self.actions = [_Action(action_name, params or [])]
        self.params = plan_params or {}
        self.domain = None


def _ctx_with_belief(user_request="Fix parser"):
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodePlnCtx,
        IntentBelief,
        IntentHypothesis,
    )

    return CodePlnCtx(
        user_request=user_request,
        belief=IntentBelief([
            IntentHypothesis(
                "Use split() to tokenize",
                ["wrong_file.py"],
                "split_based",
                confidence=0.7,
            ),
            IntentHypothesis(
                "Use regex to parse",
                ["parser.py"],
                "regex_based",
                confidence=0.3,
            ),
        ]),
    )


def _ctx_preferring_parser(user_request="Fix parser"):
    from opentamp.minimal_tamp.code_domain.plan_logic import (
        CodePlnCtx,
        IntentBelief,
        IntentHypothesis,
    )

    return CodePlnCtx(
        user_request=user_request,
        belief=IntentBelief([
            IntentHypothesis(
                "Use regex to parse",
                ["parser.py"],
                "regex_based",
                confidence=0.8,
            ),
            IntentHypothesis(
                "Change unrelated helper",
                ["wrong_file.py"],
                "helper_based",
                confidence=0.2,
            ),
        ]),
    )


def test_localize_prefers_belief_target_over_raw_confidence(tmp_path):
    """Belief-aligned files should outrank higher-confidence unrelated candidates."""
    from opentamp.minimal_tamp.code_domain import code_samplers

    (tmp_path / "parser.py").write_text("def parse_math(expr): return expr\n")
    (tmp_path / "wrong_file.py").write_text("VALUE = 1\n")

    backend = MagicMock()
    backend.localize.return_value = [
        {"file": "wrong_file.py", "confidence": 0.99, "reason": "high confidence"},
        {"file": "parser.py", "confidence": 0.40, "reason": "belief target"},
    ]

    ctx = _ctx_preferring_parser()
    ctx.repo_path = str(tmp_path)
    ctx._llm_backend = backend

    localize_plan = _Plan(
        "localize",
        [("code_repo", "CodeRepo"), ("target_file", "File")],
    )

    result = code_samplers.localize_sampler(localize_plan, 0, ctx, None)

    assert result is not None
    assert code_samplers.get_sampled_filename("target_file", ctx) == "parser.py"


def test_localization_retry_prompt_remembers_rejected_file(tmp_path):
    """Validation failure should make the next localization prompt avoid tried files."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    (tmp_path / "wrong_file.py").write_text("broken = True\n")
    (tmp_path / "parser.py").write_text("fixed = False\n")

    backend = MagicMock()
    backend.localize.side_effect = [
        [{"file": "wrong_file.py", "confidence": 0.9, "reason": "first guess"}],
        [{"file": "parser.py", "confidence": 0.95, "reason": "better guess"}],
    ]

    ctx = _ctx_with_belief()
    ctx.repo_path = str(tmp_path)
    ctx._llm_backend = backend

    localize_plan = _Plan(
        "localize",
        [("code_repo", "CodeRepo"), ("target_file", "File")],
    )
    validate_plan = _Plan("validate", [("code_repo", "CodeRepo")])

    first = code_samplers.localize_sampler(localize_plan, 0, ctx, None)
    assert first is not None
    assert code_samplers.get_sampled_filename("target_file", ctx) == "wrong_file.py"

    CodeCustomPlanLogic().modify_preds_from_failure([], ctx, validate_plan, 0)
    assert ctx.belief.top_hypothesis().fix_strategy == "regex_based"
    assert code_samplers.get_sampled_filename("target_file", ctx) is None

    second = code_samplers.localize_sampler(localize_plan, 0, ctx, None)
    assert second is not None
    assert code_samplers.get_sampled_filename("target_file", ctx) == "parser.py"

    retry_prompt = backend.localize.call_args_list[1].kwargs["user_request"]
    assert "regex_based" in retry_prompt
    assert "Files already tried and rejected: wrong_file.py" in retry_prompt


def test_localization_retry_can_reuse_only_candidate_after_validation_failure(tmp_path):
    """If the same file is the only candidate, validation retry should not dead-end."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    (tmp_path / "parser.py").write_text("fixed = False\n")

    backend = MagicMock()
    backend.localize.side_effect = [
        [{"file": "parser.py", "confidence": 0.9, "reason": "first guess"}],
        [{"file": "parser.py", "confidence": 0.95, "reason": "same file, new strategy"}],
    ]

    ctx = _ctx_preferring_parser()
    ctx.repo_path = str(tmp_path)
    ctx._llm_backend = backend

    localize_plan = _Plan(
        "localize",
        [("code_repo", "CodeRepo"), ("target_file", "File")],
    )
    validate_plan = _Plan("validate", [("code_repo", "CodeRepo")])

    assert code_samplers.localize_sampler(localize_plan, 0, ctx, None) is not None
    assert code_samplers.get_sampled_filename("target_file", ctx) == "parser.py"

    CodeCustomPlanLogic().modify_preds_from_failure([], ctx, validate_plan, 0)
    assert code_samplers.get_sampled_filename("target_file", ctx) is None

    assert code_samplers.localize_sampler(localize_plan, 0, ctx, None) is not None
    assert code_samplers.get_sampled_filename("target_file", ctx) == "parser.py"


def test_duplicate_repair_patch_is_rejected_on_retry(tmp_path):
    """A repeated patch should fail sampling instead of overwriting retry memory."""
    from opentamp.minimal_tamp.code_domain import code_samplers

    (tmp_path / "parser.py").write_text("def parse_math(expr): return expr.split()\n")

    repeated_patch = (
        "--- a/parser.py\n"
        "+++ b/parser.py\n"
        "@@ -1 +1 @@\n"
        "-def parse_math(expr): return expr.split()\n"
        "+def parse_math(expr): return parse_with_regex(expr)\n"
    )
    backend = MagicMock()
    backend.repair.return_value = repeated_patch

    ctx = _ctx_preferring_parser()
    ctx.repo_path = str(tmp_path)
    ctx._llm_backend = backend
    ctx.attempt_state.record_filename("target_file", "parser.py")

    repair_plan = _Plan(
        "repair",
        [
            ("code_repo", "CodeRepo"),
            ("target_file", "File"),
            ("patch0", "Patch"),
        ],
    )

    first = code_samplers.repair_sampler(repair_plan, 0, ctx, None)
    assert first is not None
    assert code_samplers.get_sampled_patch("patch0", ctx) == repeated_patch

    ctx.attempt_state.clear_patches()
    second = code_samplers.repair_sampler(repair_plan, 0, ctx, None)

    assert second is None
    assert code_samplers.get_sampled_patch("patch0", ctx) is None


def test_repair_compile_failure_regenerates_patch_with_attempt_memory(tmp_path):
    """Repair failure should clear the patch and ask for a materially different retry."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    parser_path = tmp_path / "parser.py"
    parser_path.write_text("def parse_math(expr):\n    return expr.split()\n")

    backend = MagicMock()
    backend.repair.side_effect = [
        (
            "--- a/parser.py\n"
            "+++ b/parser.py\n"
            "@@ -1,2 +1,2 @@\n"
            "-def parse_math(expr):\n"
            "+def parse_math(expr)\n"
            "     return expr.split()\n"
        ),
        (
            "--- a/parser.py\n"
            "+++ b/parser.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def parse_math(expr):\n"
            "-    return expr.split()\n"
            "+    return parse_with_regex(expr)\n"
        ),
    ]

    ctx = _ctx_with_belief()
    ctx.repo_path = str(tmp_path)
    ctx._llm_backend = backend
    ctx.attempt_state.record_filename("target_file", "parser.py")

    repair_plan = _Plan(
        "repair",
        [
            ("code_repo", "CodeRepo"),
            ("target_file", "File"),
            ("patch0", "Patch"),
        ],
    )

    first = code_samplers.repair_sampler(repair_plan, 0, ctx, None)
    assert first is not None
    assert "def parse_math(expr)" in code_samplers.get_sampled_patch("patch0", ctx)

    before_confidence = ctx.belief.top_hypothesis().confidence
    CodeCustomPlanLogic().modify_preds_from_failure([], ctx, repair_plan, 0)
    after_confidence = ctx.belief.top_hypothesis().confidence

    assert after_confidence < before_confidence
    assert code_samplers.get_sampled_patch("patch0", ctx) is None

    second = code_samplers.repair_sampler(repair_plan, 0, ctx, None)
    assert second is not None
    assert "parse_with_regex" in code_samplers.get_sampled_patch("patch0", ctx)

    retry_prompt = backend.repair.call_args_list[1].kwargs["user_request"]
    assert "Previous patch attempts: 1" in retry_prompt


def test_validation_failure_switches_strategy_for_next_repair(tmp_path):
    """Validate failure should shift belief and bias the next repair prompt."""
    from opentamp.minimal_tamp.code_domain import code_samplers
    from opentamp.minimal_tamp.code_domain.plan_logic import CodeCustomPlanLogic

    (tmp_path / "parser.py").write_text("def parse_math(expr):\n    return expr.split()\n")

    backend = MagicMock()
    backend.repair.side_effect = [
        (
            "--- a/parser.py\n"
            "+++ b/parser.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def parse_math(expr):\n"
            "-    return expr.split()\n"
            "+    return expr.split()  # split strategy\n"
        ),
        (
            "--- a/parser.py\n"
            "+++ b/parser.py\n"
            "@@ -1,2 +1,2 @@\n"
            " def parse_math(expr):\n"
            "-    return expr.split()\n"
            "+    return parse_with_regex(expr)\n"
        ),
    ]

    ctx = _ctx_with_belief()
    ctx.repo_path = str(tmp_path)
    ctx._llm_backend = backend
    ctx.attempt_state.record_filename("target_file", "parser.py")

    repair_plan = _Plan(
        "repair",
        [
            ("code_repo", "CodeRepo"),
            ("target_file", "File"),
            ("patch0", "Patch"),
        ],
    )
    validate_plan = _Plan("validate", [("code_repo", "CodeRepo")])

    first = code_samplers.repair_sampler(repair_plan, 0, ctx, None)
    assert first is not None
    first_prompt = backend.repair.call_args.kwargs["user_request"]
    assert "split_based" in first_prompt

    CodeCustomPlanLogic().modify_preds_from_failure([], ctx, validate_plan, 0)
    assert ctx.belief.top_hypothesis().fix_strategy == "regex_based"
    assert code_samplers.get_sampled_patch("patch0", ctx) is None

    # A validate failure normally sends the planner back through localization.
    # Re-seed the same selected file to isolate the repair-prompt contract here.
    ctx.attempt_state.record_filename("target_file", "parser.py")

    second = code_samplers.repair_sampler(repair_plan, 0, ctx, None)
    assert second is not None
    second_prompt = backend.repair.call_args.kwargs["user_request"]

    assert "regex_based" in second_prompt
    assert first_prompt != second_prompt
    assert "Previous patch attempts: 1" in second_prompt


def test_attempt_state_survives_planning_context_deepcopy():
    """Sampler outputs remain visible across OpenTAMP's copied contexts."""
    ctx = _ctx_preferring_parser()

    copied = copy.deepcopy(ctx)
    copied.attempt_state.record_filename("target_file", "parser.py")
    copied.attempt_state.record_patch("patch0", "--- patch ---")

    assert copied.attempt_state is ctx.attempt_state
    assert ctx.attempt_state.get_filename("target_file") == "parser.py"
    assert ctx.attempt_state.get_patch("patch0") == "--- patch ---"


def test_attempt_state_isolated_between_planning_contexts():
    """Separate planning contexts must not leak files or patches to each other."""
    first_ctx = _ctx_preferring_parser()
    second_ctx = _ctx_preferring_parser()

    first_ctx.attempt_state.record_filename("target_file", "parser.py")
    first_ctx.attempt_state.record_patch("patch0", "--- patch ---")

    assert second_ctx.attempt_state.get_filename("target_file") is None
    assert second_ctx.attempt_state.get_patch("patch0") is None
