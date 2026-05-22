"""Coding agent domain for OpenTAMP.

LLM-as-judge predicates with SWE-bench test integration and theory-of-mind
belief tracking over user intent. Public entry points are loaded lazily via
``__getattr__`` so importing this package does not pull in heavy optional
dependencies (torch, anthropic, deepeval) at module import time.

See ``docs/add-new-domain.md`` for the guide to building additional domains.
"""


def __getattr__(name):
    """Lazy imports to avoid pulling in heavy deps (pybullet, torch) at package load time.

    The domain parser only needs code_predicates.py, not plan_logic.py.
    Plan logic is loaded separately via the registry when actually running.
    """
    if name in ("get_plan_ctx", "CodeCustomPlanLogic", "CodePlnCtx",
                "IntentBelief", "IntentHypothesis"):
        from opentamp.minimal_tamp.code_domain.plan_logic import (
            get_plan_ctx,
            CodeCustomPlanLogic,
            CodePlnCtx,
            IntentBelief,
            IntentHypothesis,
        )
        _exports = {
            "get_plan_ctx": get_plan_ctx,
            "CodeCustomPlanLogic": CodeCustomPlanLogic,
            "CodePlnCtx": CodePlnCtx,
            "IntentBelief": IntentBelief,
            "IntentHypothesis": IntentHypothesis,
        }
        return _exports[name]
    if name == "CodeEnv":
        from opentamp.minimal_tamp.code_domain.code_env import CodeEnv
        return CodeEnv
    if name == "CodeCustomRolloutLogic":
        from opentamp.minimal_tamp.code_domain.rollout_logic import CodeCustomRolloutLogic
        return CodeCustomRolloutLogic
    if name in ("SWEBenchTask", "load_swebench_task", "load_swebench_tasks",
                "make_mock_task"):
        from opentamp.minimal_tamp.code_domain import swebench_loader
        return getattr(swebench_loader, name)
    if name == "CodeSWEBenchTaskLoader":
        from opentamp.minimal_tamp.code_domain.task_loader import CodeSWEBenchTaskLoader
        return CodeSWEBenchTaskLoader
    if name in ("CodeTraceDataset", "CodeDecisionFeatureBuilder"):
        from opentamp.minimal_tamp.code_domain import dataset
        return getattr(dataset, name)
    if name == "CodeFileRanker":
        from opentamp.minimal_tamp.code_domain.policy import CodeFileRanker
        return CodeFileRanker
    if name == "LLMBackend":
        from opentamp.minimal_tamp.code_domain.llm_backend import LLMBackend
        return LLMBackend
    if name == "DockerRunner":
        from opentamp.minimal_tamp.code_domain.docker_runner import DockerRunner
        return DockerRunner
    if name == "CodeDomainConfig":
        from opentamp.minimal_tamp.code_domain.domain_config import CodeDomainConfig
        return CodeDomainConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "get_plan_ctx",
    "CodeCustomPlanLogic",
    "CodePlnCtx",
    "IntentBelief",
    "IntentHypothesis",
    "CodeEnv",
    "CodeCustomRolloutLogic",
    "SWEBenchTask",
    "load_swebench_task",
    "load_swebench_tasks",
    "make_mock_task",
    "CodeSWEBenchTaskLoader",
    "CodeTraceDataset",
    "CodeDecisionFeatureBuilder",
    "CodeFileRanker",
    "LLMBackend",
    "DockerRunner",
    "CodeDomainConfig",
]
