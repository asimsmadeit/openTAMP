"""Generic task loading hook for OpenTAMP domains."""

import importlib


TASK_LOADER_REGISTRY = {
    "none": "opentamp.minimal_tamp.core.task_loader.NoOpTaskLoader",
    "code_swebench": "opentamp.minimal_tamp.code_domain.task_loader.CodeSWEBenchTaskLoader",
}


class DomainTaskLoader:
    """Domain extension point for task-indexed environment resets."""

    def __init__(self, config=None):
        self.config = config

    def __iter__(self):
        return self.iter_tasks()

    def iter_tasks(self, limit=None):
        raise NotImplementedError

    def reset_env_for_task(self, env, task):
        if task is None:
            return _normalize_reset_result(env.reset())
        return _normalize_reset_result(env.reset(options={"task": task}))

    def build_plan_context(self, env, task, get_plan_ctx, **kwargs):
        return get_plan_ctx(env, **kwargs)


class NoOpTaskLoader(DomainTaskLoader):
    """Default loader that preserves existing non-task-indexed domains."""

    def iter_tasks(self, limit=None):
        count = 1 if limit is None else int(limit)
        for _ in range(max(0, count)):
            yield None


def load_task_loader_class(task_loader_type):
    if not task_loader_type:
        task_loader_type = "none"
    if task_loader_type in TASK_LOADER_REGISTRY:
        import_path = TASK_LOADER_REGISTRY[task_loader_type]
    elif "." in task_loader_type:
        import_path = task_loader_type
    else:
        raise ValueError(f"Unknown task loader type: {task_loader_type}")
    module_path, class_name = import_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def load_task_loader_from_config(config):
    env_config = getattr(config, "env", None)
    loader_type = getattr(env_config, "task_loader_type", "none")
    return load_task_loader_class(loader_type)(config)


def _normalize_reset_result(reset_result):
    if isinstance(reset_result, tuple) and len(reset_result) == 2:
        return reset_result
    return reset_result, {}
