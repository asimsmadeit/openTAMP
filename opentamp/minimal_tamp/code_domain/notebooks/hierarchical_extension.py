"""
Extension: From Flat Agent Loop to Hierarchical Planning
=========================================================

This builds directly on the flat agent prototype above.
We take the SAME tasks and test harness, but add the OpenTAMP
planning layer to address the three failure modes identified:

1. No constraint memory  -> Predicate system
2. No strategic diversity -> Belief tracking (Theory of Mind)
3. No failure abstraction -> Backtracking with modify_preds_from_failure

Run these cells AFTER the flat agent prototype cells.
"""

# %% [markdown]
# ## Part 2: Adding the Hierarchical Planning Layer
#
# The flat agent loop above fails because it has no memory, no strategy
# switching, and no failure understanding. Below we add the OpenTAMP
# domain components that solve each of these.
#
# **Key idea**: We don't replace the LLM or the test harness.
# We add a *planning layer on top* that decides WHAT to do and
# TRACKS what's working.

# %% [markdown]
# ### 2.1: The Predicate System (Constraint Memory)
#
# The flat loop has no memory of which tests were passing before a fix.
# Our predicate system tracks this explicitly. Each predicate is a
# constraint that must be satisfied before the next action can proceed.

# %%
import sys, os

# Add repo root to path
REPO_ROOT = os.path.abspath(os.path.join(os.getcwd(), "..", "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from opentamp.minimal_tamp.code_domain.plan_logic import (
    CodeCustomPlanLogic,
    CodePlnCtx,
    IntentBelief,
    IntentHypothesis,
)

# Start with a planning context — like the flat loop's initial state
# but with EXPLICIT tracking of what's satisfied
ctx = CodePlnCtx(
    user_request="Write parse_math(expr) that evaluates simple math expressions",
    fail_to_pass_tests=["basic_add", "no_spaces", "mixed_spacing", "subtract_neg"],
    pass_to_pass_tests=["single_number", "extra_spaces", "chain", "zero"],
)

print("=== Initial Planning State ===")
print(f"Files found:    {ctx.code_state['files']}")
print(f"Compiles:       {ctx.code_state['compiles']}")
print(f"Test results:   {ctx.test_results}")
print()
print("The flat loop has NONE of this tracking.")
print("It just retries blindly and can't detect regressions.")

# %% [markdown]
# ### 2.2: Predicates Gate the Plan
#
# In the flat loop, the agent can attempt anything at any time.
# In our system, actions have **preconditions** that must be met:
#
# - `repair` requires `FileExists` (must localize first)
# - `validate` requires `CodeCompiles` (must have working code first)
#
# This prevents wasted work — no point running tests on code that
# doesn't compile.

# %%
logic = CodeCustomPlanLogic()

# Simulate: what does env_step do after each action?
# This is what the backtracking planner calls after each refinement.

print("=== Simulating the Planning Loop ===\n")

# --- After localize ---
class FakeAction:
    def __init__(self, name, params=None):
        self.name = name
        self.params = params or []

class FakeParam:
    def __init__(self, name, ptype):
        self.name = name
        self._type = ptype
    def get_type(self):
        return self._type

class FakePlan:
    def __init__(self, actions):
        self.actions = actions

file_param = FakeParam("parser.py", "File")
repo_param = FakeParam("code_repo", "CodeRepo")
localize_action = FakeAction("localize", params=[repo_param, file_param])
plan = FakePlan([localize_action])

logic.env_step(ctx, plan, 0)
print("After LOCALIZE:")
print(f"  FileExists(parser.py) = {ctx.code_state['files'].get('parser.py', {}).get('exists', False)}")
print(f"  -> repair's precondition is now satisfied")
print()

# --- After repair ---
repair_action = FakeAction("repair", params=[repo_param])
plan = FakePlan([repair_action])

logic.env_step(ctx, plan, 0)
print("After REPAIR:")
print(f"  CodeCompiles = {ctx.code_state['compiles']}")
print(f"  -> validate's precondition is now satisfied")
print()

# --- After validate ---
validate_action = FakeAction("validate", params=[repo_param])
plan = FakePlan([validate_action])

logic.env_step(ctx, plan, 0)
print("After VALIDATE:")
print(f"  Test results: {ctx.test_results}")
all_pass = all(ctx.test_results.get(t, False) for t in
               ctx.fail_to_pass_tests + ctx.pass_to_pass_tests)
print(f"  AllTestsPass = {all_pass}")
print()
print("The flat loop never tracks this — it can't tell if a fix")
print("broke previously-passing tests (the regression problem).")

# %% [markdown]
# ### 2.3: Belief Tracking (Strategic Diversity)
#
# The flat loop's biggest failure: when `merge_intervals` failed,
# the agent produced **identical code 5 times**. It had no mechanism
# to try a different strategy.
#
# Our belief system maintains multiple hypotheses about what approach
# to take. When one fails, confidence shifts to alternatives.

# %%
# Two hypotheses about how to fix parse_math
h1 = IntentHypothesis(
    description="Use str.split() to tokenize, then evaluate left-to-right",
    target_files=["parser.py"],
    fix_strategy="split_based",
    confidence=0.6,
)
h2 = IntentHypothesis(
    description="Use regex to find all numbers and operators, then evaluate",
    target_files=["parser.py"],
    fix_strategy="regex_based",
    confidence=0.4,
)

belief = IntentBelief([h1, h2])
print("=== Initial Belief State ===")
print(f"  Strategy 1 (split): confidence = {h1.confidence:.2f}")
print(f"  Strategy 2 (regex): confidence = {h2.confidence:.2f}")
print(f"  Certain? {belief.is_certain()}")
print()

# --- Attempt 1: split-based approach, some tests fail ---
# This is what happened in the flat loop: split works for spaced
# input but fails on "1+2" (no spaces)
print("--- Attempt 1: split-based, 'no_spaces' test fails ---")
belief.update_from_test_results(
    {"basic_add": True, "no_spaces": False, "mixed_spacing": False,
     "single_number": True, "extra_spaces": True},
    {}
)
print(f"  Strategy 1 (split): confidence = {h1.confidence:.3f}")
print(f"  Strategy 2 (regex): confidence = {h2.confidence:.3f}")
print()

# --- Attempt 2: still failing, split can't handle no-space input ---
print("--- Attempt 2: split-based still failing ---")
belief.update_from_test_results(
    {"basic_add": True, "no_spaces": False, "chain": True,
     "subtract_neg": False},
    {}
)
print(f"  Strategy 1 (split): confidence = {h1.confidence:.3f}")
print(f"  Strategy 2 (regex): confidence = {h2.confidence:.3f}")
print(f"  Certain? {belief.is_certain()}")
print()

# --- The flat loop would keep trying split. We switch strategies. ---
print("--- Belief shifting: regex approach gaining confidence ---")
# Simulate validation failure triggering modify_preds_from_failure
top_before = belief.top_hypothesis()
print(f"  Top hypothesis BEFORE failure: {top_before.fix_strategy}")

# Penalize current top (what modify_preds_from_failure does)
top_before.confidence *= 0.5
for h in belief.hypotheses:
    if h is not top_before:
        h.confidence *= 1.3
belief._normalize()

top_after = belief.top_hypothesis()
print(f"  Top hypothesis AFTER failure:  {top_after.fix_strategy}")
print(f"  Strategy 1 (split): confidence = {h1.confidence:.3f}")
print(f"  Strategy 2 (regex): confidence = {h2.confidence:.3f}")
print()
print("The planner would now generate code using REGEX instead of SPLIT.")
print("The flat loop has no mechanism for this strategy switch.")

# %% [markdown]
# ### 2.4: Failure Recovery (Backtracking)
#
# When the flat loop's agent regressed from 11/13 to 7/13 on parse_math,
# it had no way to recover. Our `modify_preds_from_failure()` detects
# this and forces replanning with updated information.

# %%
print("=== Failure Recovery Demo ===\n")

# Simulate: validation failed (tests regressed)
ctx2 = CodePlnCtx(
    user_request="Write parse_math(expr)",
    fail_to_pass_tests=["no_spaces", "mixed_spacing"],
    pass_to_pass_tests=["basic_add", "single_number", "chain"],
    belief=IntentBelief([
        IntentHypothesis("split-based parsing", ["parser.py"], "split_based", 0.7),
        IntentHypothesis("regex-based parsing", ["parser.py"], "regex_based", 0.3),
    ]),
)

print("Before failure recovery:")
print(f"  Top strategy: {ctx2.belief.top_hypothesis().fix_strategy} "
      f"(conf={ctx2.belief.top_hypothesis().confidence:.2f})")

# modify_preds_from_failure is called when validation fails
validate_action = FakeAction("validate")
plan = FakePlan([validate_action])
plan.params = {}  # simplified for demo

fail_info = []
logic.modify_preds_from_failure(fail_info, ctx2, plan, 0)

print("\nAfter failure recovery (modify_preds_from_failure):")
print(f"  Top strategy: {ctx2.belief.top_hypothesis().fix_strategy} "
      f"(conf={ctx2.belief.top_hypothesis().confidence:.2f})")
print()
print("The planner now knows to try regex instead of split.")
print("This is exactly the 'strategic backtracking' the flat loop lacks.")

# %% [markdown]
# ### 2.5: Side-by-Side Comparison
#
# | Problem | Flat Agent Loop | With OpenTAMP Planning Layer |
# |---------|----------------|------------------------------|
# | **Constraint memory** | None — fixes break passing tests | Predicates track every test's status |
# | **Strategic diversity** | Repeats identical code | Belief shifts to alternative hypotheses |
# | **Failure abstraction** | Sees "test failed", retries blindly | `modify_preds_from_failure` understands what went wrong |
# | **Regression detection** | Impossible | `TestPasses` predicates detect when passing tests break |
# | **Action gating** | Agent can do anything anytime | Preconditions enforce localize → repair → validate |
#
# ### 2.6: What's Next
#
# The infrastructure is built. The remaining step is **planner distillation**:
#
# 1. Run this planning loop on many SWE-bench tasks to collect training data
# 2. Train a neural network to replicate the planner's decisions
# 3. The learned policy replaces the symbolic planner + LLM calls
#
# This is the core research contribution: can we distill hierarchical
# planning knowledge into a neural policy that retains the constraint
# memory, strategic diversity, and failure recovery properties?
