"""Planner strategy implementations for seeding OpenTAMP plans.

Most domains use Fast Downward to generate the high-level action sequence.
Some domains have a fixed high-level skeleton and only need OpenTAMP to
materialize that skeleton into a normal Plan object.
"""

from opentamp.core.internal_repr.plan import Plan


class PlannerStrategy:
    """Interface for high-level plan seed generation."""

    def plan(self, ot_objs, prefix=None, label="temp_plan", plan_lock=None, start_act=0):
        raise NotImplementedError


class FDPlannerStrategy(PlannerStrategy):
    """Fast Downward-backed planner strategy matching the historical path."""

    def plan(self, ot_objs, prefix=None, label="temp_plan", plan_lock=None, start_act=0):
        if plan_lock is not None:
            with plan_lock:
                plan_str = ot_objs.hl_solver.run_planner(
                    ot_objs.prob_str,
                    ot_objs.dom_str,
                    prefix=prefix,
                    label=label,
                )
        else:
            plan_str = ot_objs.hl_solver.run_planner(
                ot_objs.prob_str,
                ot_objs.dom_str,
                prefix=prefix,
                label=label,
            )

        if plan_str == Plan.IMPOSSIBLE:
            return None

        return ot_objs.hl_solver.get_plan(plan_str, ot_objs.domain, ot_objs.problem)


class FixedSequencePlannerStrategy(PlannerStrategy):
    """Build a high-level plan from a configured action sequence."""

    def __init__(self, action_sequence):
        self.action_sequence = _normalize_action_sequence(action_sequence)
        if not self.action_sequence:
            raise ValueError("FixedSequencePlannerStrategy requires at least one action")

    def plan(self, ot_objs, prefix=None, label="temp_plan", plan_lock=None, start_act=0):
        prefix = list(prefix or [])
        suffix_start = max(len(prefix), int(start_act or 0))
        plan_str = list(prefix)

        for idx, (name, args) in enumerate(self.action_sequence[suffix_start:], start=suffix_start):
            plan_str.append("%d: %s %s" % (idx, name, " ".join(args)))

        if not plan_str:
            return None

        return ot_objs.hl_solver.get_plan(plan_str, ot_objs.domain, ot_objs.problem)


def load_planner_strategy_from_config(config):
    """Construct a planner strategy from TAMPConfig or PlanningConfig."""
    planning = getattr(config, "planning", config)
    strategy_name = getattr(planning, "planner_strategy", "fd")
    if strategy_name == "fd":
        return FDPlannerStrategy()
    if strategy_name == "fixed_sequence":
        return FixedSequencePlannerStrategy(
            getattr(planning, "fixed_action_sequence", [])
        )
    raise ValueError("Unknown planner_strategy: %s" % strategy_name)


def _normalize_action_sequence(action_sequence):
    normalized = []
    for item in action_sequence or []:
        if isinstance(item, dict):
            name = item["name"]
            args = item.get("args", [])
        elif isinstance(item, str):
            parts = item.split()
            if parts and parts[0].endswith(":"):
                parts = parts[1:]
            if not parts:
                continue
            name, args = parts[0], parts[1:]
        else:
            parts = list(item)
            if not parts:
                continue
            name, args = parts[0], parts[1:]
        normalized.append((str(name).lower(), [str(arg).lower() for arg in args]))
    return normalized
