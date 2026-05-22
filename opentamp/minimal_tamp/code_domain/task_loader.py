"""Task loader for SWE-bench code-domain planning runs."""

import os
import shutil
import tempfile

from opentamp.minimal_tamp.core.task_loader import DomainTaskLoader
from opentamp.minimal_tamp.code_domain.attempt_state import CodeAttemptState
from opentamp.minimal_tamp.code_domain.swebench_loader import (
    load_swebench_tasks,
    make_mock_task,
)


class CodeSWEBenchTaskLoader(DomainTaskLoader):
    """Load SWE-bench tasks and bind them to CodeEnv/CodePlnCtx."""

    def __init__(self, config=None):
        super().__init__(config)
        self.env_config = getattr(config, "env", None)
        self._tasks = None
        self._loaded_limit = None
        self._mock_repo_root = None

    def iter_tasks(self, limit=None):
        tasks = self._load_tasks(limit)
        for task in tasks:
            yield task

    def reset_env_for_task(self, env, task):
        self._ensure_docker_runner(env, task)
        obs, info = env.reset(options={"task": task})
        self._sync_repo_path(env, task)
        return obs, info

    def build_plan_context(self, env, task, get_plan_ctx, **kwargs):
        pln_ctx = get_plan_ctx(env, **kwargs)
        pln_ctx.env = env
        pln_ctx.task = task
        pln_ctx.repo_path = self._resolve_repo_path(env, task)
        pln_ctx.attempt_state = CodeAttemptState()
        if hasattr(env, "_llm_backend"):
            pln_ctx._llm_backend = env._llm_backend
        elif hasattr(env, "llm_backend") and env.llm_backend is not None:
            pln_ctx._llm_backend = env.llm_backend
        return pln_ctx

    def _load_tasks(self, limit=None):
        dataset_name = getattr(self.env_config, "dataset_name", "") or "mock"
        dataset_split = getattr(self.env_config, "dataset_split", "test")
        dataset_limit = getattr(self.env_config, "dataset_limit", None)
        effective_limit = _merge_limits(limit, dataset_limit)
        load_limit = dataset_limit if dataset_limit is not None else limit

        if self._tasks is not None and not _needs_reload(self._loaded_limit, load_limit):
            return _limit_tasks(self._tasks, effective_limit)

        if dataset_name == "mock":
            count = load_limit if load_limit is not None else 1
            self._tasks = self._make_mock_tasks(count)
            self._loaded_limit = count
        else:
            self._tasks = load_swebench_tasks(
                dataset_name=dataset_name,
                split=dataset_split,
                limit=load_limit,
            )
            self._loaded_limit = load_limit
        return _limit_tasks(self._tasks, effective_limit)

    def _make_mock_tasks(self, count):
        self._mock_repo_root = tempfile.mkdtemp(prefix="opentamp_code_mock_")
        tasks = []
        for idx in range(count):
            instance_id = f"mock__repo-{idx + 1:03d}"
            repo_path = os.path.join(self._mock_repo_root, instance_id)
            os.makedirs(repo_path, exist_ok=True)
            with open(os.path.join(repo_path, "utils.py"), "w") as f:
                f.write("def buggy():\n    return 'broken'\n")
            task = make_mock_task(instance_id=instance_id)
            task.repo_path = repo_path
            tasks.append(task)
        return tasks

    def _ensure_docker_runner(self, env, task):
        config = getattr(env, "config", None)
        docker_cfg = getattr(config, "docker", None)
        if docker_cfg is None or not getattr(docker_cfg, "enabled", False):
            return
        existing_runner = getattr(env, "docker_runner", None)
        if existing_runner is not None:
            existing_task = getattr(existing_runner, "task", None)
            if _same_task(existing_task, task):
                return
            cleanup = getattr(existing_runner, "cleanup", None)
            if callable(cleanup):
                cleanup()
            env.docker_runner = None

        if not shutil.which("docker"):
            if _is_mock_task(task):
                return
            raise RuntimeError(
                "Docker is enabled for a real SWE-bench task, but the docker "
                "executable was not found on PATH."
            )

        if getattr(env, "docker_runner", None) is not None:
            return
        from opentamp.minimal_tamp.code_domain.docker_runner import DockerRunner
        env.docker_runner = DockerRunner(task, docker_cfg)

    def _sync_repo_path(self, env, task):
        repo_path = self._resolve_repo_path(env, task)
        if repo_path:
            task.repo_path = repo_path

    def _resolve_repo_path(self, env, task):
        if task is not None and getattr(task, "repo_path", ""):
            return task.repo_path
        runner = getattr(env, "docker_runner", None)
        if runner is not None and getattr(runner, "repo_dir", None):
            return runner.repo_dir
        return ""


def _merge_limits(primary, secondary):
    limits = [limit for limit in (primary, secondary) if limit is not None]
    if not limits:
        return None
    return min(int(limit) for limit in limits)


def _needs_reload(loaded_limit, requested_load_limit):
    if loaded_limit is None:
        return False
    if requested_load_limit is None:
        return True
    return int(requested_load_limit) > int(loaded_limit)


def _limit_tasks(tasks, limit):
    if limit is None:
        return list(tasks)
    return list(tasks)[:int(limit)]


def _same_task(left, right):
    return getattr(left, "instance_id", None) == getattr(right, "instance_id", None)


def _is_mock_task(task):
    if task is None:
        return True
    return getattr(task, "repo", "") == "mock/repo"
