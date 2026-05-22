"""Gymnasium environment for the coding agent domain.

Pure executor: samplers (code_samplers.py) own LLM calls; this env only
applies pre-sampled parameters (apply a patch, run tests). In mock mode
(no docker_runner), operations return synthetic success data for testing.

Observation: flat vector [file_flags | compiles | test_flags | belief_certain]
    Size: MAX_FILES + 1 + MAX_TESTS + 1 = 72

Action: dict dispatched by step(). Preferred form (sampler-based planning):
    {"action_name": "localize" | "repair" | "validate",
     "params": {"file_name": str, "patch": str, ...}}
Legacy form (control-level, still used by rollout_logic):
    {"op": "apply_patch" | "run_tests" | ..., "params": {...}}

Compatible with the minimal_tamp framework's PlanServer/RolloutServer.
"""

import numpy as np

from opentamp.minimal_tamp.code_domain.constants import (
    ACTION_LOCALIZE, ACTION_REPAIR, ACTION_VALIDATE,
)


class CodeEnv:
    """Gymnasium-style environment for the coding agent.

    Implements reset(), step(), get_state(), render(), is_success(), close().
    Uses the same interface pattern as Nav2DRoomsEnv.

    When llm_backend and docker_runner are None, runs in mock mode
    where all operations return synthetic success data.
    """

    MAX_FILES = 20
    MAX_TESTS = 50

    def __init__(self, task=None, llm_backend=None, docker_runner=None,
                 config=None, **kwargs):
        self.task = task
        self.config = config

        # LLM backend kept on env only for legacy (op-level) rollout path;
        # the planning flow calls the LLM via samplers, not via the env.
        if config is not None and llm_backend is None:
            api_key = config.llm.resolve_api_key()
            if api_key:
                from opentamp.minimal_tamp.code_domain.llm_backend import LLMBackend
                llm_backend = LLMBackend(config.llm)

        if config is not None and docker_runner is None:
            if config.docker.enabled:
                import shutil
                if shutil.which("docker"):
                    from opentamp.minimal_tamp.code_domain.docker_runner import DockerRunner
                    docker_runner = DockerRunner(task, config.docker) if task else None

        self.llm_backend = llm_backend
        self.docker_runner = docker_runner
        self.artifact_store = None

        # Observation space dimensions
        self._obs_dim = self.MAX_FILES + 1 + self.MAX_TESTS + 1

        # Internal state
        self.user_request = ""
        self.code_state = {
            "files": {},
            "diff": "",
            "compiles": False,
            "compile_observed": False,
            "ready_to_validate": False,
            "test_output": "",
            "compile_output": None,
            "baseline_test_execution_output": None,
            "test_execution_output": None,
            "validation_results": {},
            "validation_summary": None,
        }
        self.test_results = {}
        self.baseline_test_results = {}
        self.baseline_test_execution = {}
        self.fail_to_pass_tests = []
        self.pass_to_pass_tests = []
        self.belief = None

        # Flat state vector
        self._state = np.zeros(self._obs_dim, dtype=np.float32)

        # Tracking
        self.action_history = []
        self.step_count = 0

    def reset(self, seed=None, options=None):
        """Reset for a new task.

        Args:
            seed: Random seed (unused in code domain, kept for interface).
            options: Dict with optional 'task' key (SWEBenchTask).

        Returns:
            (observation, info_dict)
        """
        task = (options or {}).get("task", self.task)
        if task is not None:
            self.task = task
            self.user_request = task.user_request
            self.fail_to_pass_tests = list(task.fail_to_pass_tests)
            self.pass_to_pass_tests = list(task.pass_to_pass_tests)
            self.code_state = {
                "files": {},
                "diff": "",
                "compiles": False,
                "compile_observed": False,
                "ready_to_validate": False,
                "test_output": "",
                "compile_output": None,
                "baseline_test_execution_output": None,
                "test_execution_output": None,
                "validation_results": {},
                "validation_summary": None,
            }
            # fail_to_pass start as False, pass_to_pass start as True
            self.baseline_test_results = {
                t: False for t in task.fail_to_pass_tests
            }
            self.baseline_test_results.update({
                t: True for t in task.pass_to_pass_tests
            })
            self.baseline_test_execution = {}
            self.test_results = dict(self.baseline_test_results)

        self.action_history = []
        self.step_count = 0
        self.belief = None

        # Set up Docker runner for this task if available
        if self.docker_runner and task is not None:
            self.docker_runner.task = task
            self.docker_runner.setup()
            self._capture_baseline_tests()

        self._update_state_vector()

        return self._get_obs(), {"task_id": getattr(task, "instance_id", "unknown")}

    def step(self, action):
        """Execute one step.

        Accepts two action shapes:
            {"action_name": "<action>", "params": {...}}   # primary (sampler flow)
            {"op": "<control>", "params": {...}}           # legacy (rollout)

        In the sampler flow, the sampler has already picked the filename /
        generated the patch; step() just executes the already-decided operation.

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        action_name = action.get("action_name", "") if isinstance(action, dict) else ""
        op = action.get("op", "") if isinstance(action, dict) else ""
        params = action.get("params", {}) if isinstance(action, dict) else {}

        info = {}
        if action_name:
            info["action_name"] = action_name
            self._dispatch_action(action_name, params, info)
        else:
            info["op"] = op
            self._dispatch_op(op, params, info)

        self.action_history.append(action)
        self.step_count += 1
        self._update_state_vector()

        reward = 0.0
        terminated = False
        truncated = False

        if self.is_success():
            reward = 1.0
            terminated = True

        if self.step_count >= 30:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, info

    def _dispatch_action(self, action_name, params, info):
        """Execute one planner-level action using pre-sampled params."""
        if action_name == ACTION_LOCALIZE:
            file_name = params.get("file_name", "")
            symbolic = params.get("symbolic_name", "")
            if file_name:
                content = params.get("file_content", "")
                if not content and self.docker_runner:
                    content = self.docker_runner.get_file_content(file_name)
                entry = {"exists": True, "content": content, "real_path": file_name}
                files = self.code_state.setdefault("files", {})
                files[file_name] = entry
                # Also key by symbolic param name so predicates that look up
                # files[<param.name>] succeed. Predicates operate on the
                # symbolic plan parameters, not on real filesystem paths.
                if symbolic and symbolic != file_name:
                    files[symbolic] = entry
                info["file_selected"] = file_name

        elif action_name == ACTION_REPAIR:
            patch = params.get("patch", "")
            compiles = False
            if patch:
                self.code_state["diff"] = patch
                patch_artifact_id = self._store_text_artifact(
                    "applied_patch", patch, action_name=action_name
                )
                if patch_artifact_id:
                    self.code_state["diff_artifact_id"] = patch_artifact_id
                    info["patch_artifact_id"] = patch_artifact_id
                if self.docker_runner:
                    compiles = self.docker_runner.apply_patch(patch)
                    self._record_compile_output(info, action_name)
                    self._record_repo_diff(info, action_name)
                else:
                    # Mock: assume non-empty patch compiles
                    compiles = True
                    self.code_state["repo_diff"] = patch
            self.code_state["compiles"] = compiles
            self.code_state["compile_observed"] = True
            self.code_state["ready_to_validate"] = bool(patch)
            info["compiles"] = compiles
            info["patch_applied"] = bool(patch)

        elif action_name == ACTION_VALIDATE:
            test_names = params.get(
                "tests", self.fail_to_pass_tests + self.pass_to_pass_tests
            )
            results = self._run_tests_or_mock(test_names)
            validation_results, validation_summary = self._evaluate_validation_results(
                test_names, results,
                getattr(self.docker_runner, "last_test_results", {}) or {},
            )
            self.test_results.update({
                name: record["passed"]
                for name, record in validation_results.items()
            })
            self.code_state["validation_results"] = validation_results
            self.code_state["validation_summary"] = validation_summary
            self.code_state["test_output"] = str(self.test_results)
            self._record_test_execution_output(info, action_name)
            self._record_validation_output(info, action_name)
            test_artifact_id = self._store_text_artifact(
                "test_output", self.code_state["test_output"],
                action_name=action_name,
            )
            if test_artifact_id:
                self.code_state["test_output_artifact_id"] = test_artifact_id
                info["test_output_artifact_id"] = test_artifact_id
            info["test_results"] = dict(self.test_results)
            info["validation_results"] = validation_results
            info["validation_summary"] = validation_summary

        else:
            info["error"] = f"Unknown action: {action_name}"

    def _dispatch_op(self, op, params, info):
        """Legacy control-level dispatch for rollout/test compatibility."""
        from opentamp.minimal_tamp.code_domain import code_samplers

        if op == "search_codebase":
            # LLM ran in the sampler. Return a synthetic placeholder for the
            # legacy mock path (rollout/tests); real search lives in samplers.
            info["search_results"] = [
                {"file": "mock_file.py", "confidence": 0.9, "reason": "mock"}
            ]

        elif op == "select_file":
            fname = params.get("file", "")
            if not fname or not ("." in fname or "/" in fname):
                # Look up what the sampler chose for this param name
                cached = code_samplers.get_sampled_filename(fname or "target_file")
                if cached:
                    fname = cached
            if fname:
                content = ""
                if self.docker_runner:
                    content = self.docker_runner.get_file_content(fname)
                self.code_state.setdefault("files", {})[fname] = {
                    "exists": True, "content": content,
                }
                info["file_selected"] = fname

        elif op == "generate_patch":
            # LLM ran in repair_sampler; expose it. Fall back to a synthetic
            # placeholder for the legacy mock path.
            patch = params.get("patch") or code_samplers.get_sampled_patch("patch0") or "--- mock patch ---"
            self.code_state["diff"] = patch
            patch_artifact_id = self._store_text_artifact(
                "generated_patch", patch, action_name=op
            )
            if patch_artifact_id:
                self.code_state["diff_artifact_id"] = patch_artifact_id
                info["patch_artifact_id"] = patch_artifact_id
            info["patch"] = patch

        elif op == "apply_patch":
            patch = params.get("patch", "") or self.code_state.get("diff", "")
            if patch and self.docker_runner:
                success = self.docker_runner.apply_patch(patch)
                self._record_compile_output(info, op)
                self._record_repo_diff(info, op)
            else:
                # Mock mode: rollout's control-level flow assumes apply_patch
                # succeeds unless we have real Docker that says otherwise.
                success = True
                self.code_state["repo_diff"] = patch
            self.code_state["compiles"] = success
            self.code_state["compile_observed"] = True
            info["compiles"] = success

        elif op == "check_syntax":
            success = (
                self.docker_runner.check_syntax()
                if self.docker_runner
                else self.code_state.get("compiles", False)
            )
            if self.docker_runner:
                self._record_compile_output(info, op)
            self.code_state["compiles"] = success
            self.code_state["compile_observed"] = True
            info["compiles"] = success

        elif op == "run_tests":
            results = self._run_tests_or_mock(params.get("tests", []))
            validation_results, validation_summary = self._evaluate_validation_results(
                params.get("tests", []), results,
                getattr(self.docker_runner, "last_test_results", {}) or {},
            )
            self.test_results.update({
                name: record["passed"]
                for name, record in validation_results.items()
            })
            self.code_state["validation_results"] = validation_results
            self.code_state["validation_summary"] = validation_summary
            self.code_state["test_output"] = str(self.test_results)
            self._record_test_execution_output(info, op)
            self._record_validation_output(info, op)
            test_artifact_id = self._store_text_artifact(
                "test_output", self.code_state["test_output"], action_name=op
            )
            if test_artifact_id:
                self.code_state["test_output_artifact_id"] = test_artifact_id
                info["test_output_artifact_id"] = test_artifact_id
            info["test_results"] = dict(self.test_results)
            info["validation_results"] = validation_results
            info["validation_summary"] = validation_summary

        elif op == "evaluate_intent":
            pass  # handled by UserIntentSatisfied predicate

        else:
            info["error"] = f"Unknown operation: {op}"

    def _run_tests_or_mock(self, test_names):
        """Run tests via Docker or return synthetic mock results."""
        if self.docker_runner:
            return self.docker_runner.run_tests(test_names)
        results = {}
        for t in test_names:
            if t in self.pass_to_pass_tests:
                results[t] = True
            elif t in self.fail_to_pass_tests:
                results[t] = True  # mock: assume repair worked
            else:
                results[t] = self.test_results.get(t, False)
        return results

    def _capture_baseline_tests(self):
        test_names = self.fail_to_pass_tests + self.pass_to_pass_tests
        if not test_names:
            return
        baseline = self.docker_runner.run_tests(test_names)
        self.baseline_test_results = dict(baseline)
        self.baseline_test_execution = (
            getattr(self.docker_runner, "last_test_results", {}) or {}
        )
        self.test_results = dict(baseline)
        self.code_state["baseline_test_execution_output"] = self.baseline_test_execution
        artifact_id = self._store_json_artifact(
            "baseline_test_execution_output",
            self.baseline_test_execution,
            action_name="baseline",
        )
        if artifact_id:
            self.code_state["baseline_test_execution_output_artifact_id"] = artifact_id

    def _record_repo_diff(self, info, action_name):
        current_diff = ""
        if self.docker_runner and hasattr(self.docker_runner, "current_diff"):
            current_diff = self.docker_runner.current_diff()
        if not current_diff:
            current_diff = self.code_state.get("diff", "")
        self.code_state["repo_diff"] = current_diff
        if not current_diff:
            return
        artifact_id = self._store_text_artifact(
            "repo_diff", current_diff, action_name=action_name
        )
        if artifact_id:
            self.code_state["repo_diff_artifact_id"] = artifact_id
            info["repo_diff_artifact_id"] = artifact_id

    def _evaluate_validation_results(self, test_names, post_results, post_execution):
        validation = {}
        f2p = set(self.fail_to_pass_tests)
        p2p = set(self.pass_to_pass_tests)
        for test_name in test_names:
            category = (
                "fail_to_pass" if test_name in f2p
                else "pass_to_pass" if test_name in p2p
                else "unknown"
            )
            baseline_record = self.baseline_test_execution.get(test_name, {})
            post_record = (post_execution or {}).get(test_name, {})
            baseline_passed = bool(self.baseline_test_results.get(test_name, False))
            post_passed = bool(post_results.get(test_name, False))
            baseline_executable = self._record_executable(
                baseline_record, default=not self.docker_runner
            )
            post_executable = self._record_executable(
                post_record, default=not self.docker_runner
            )
            status, passed, counts = self._validation_status(
                category,
                baseline_executable,
                baseline_passed,
                post_executable,
                post_passed,
            )
            validation[test_name] = {
                "category": category,
                "baseline_executable": baseline_executable,
                "baseline_passed": baseline_passed,
                "post_patch_executable": post_executable,
                "post_patch_passed": post_passed,
                "status": status,
                "passed": passed,
                "counts_for_success": counts,
                "baseline_returncode": baseline_record.get("returncode"),
                "post_patch_returncode": post_record.get("returncode"),
                "pytest_name": post_record.get("pytest_name") or baseline_record.get("pytest_name"),
            }
        return validation, self._validation_summary(validation)

    @staticmethod
    def _record_executable(record, default=False):
        if not record:
            return bool(default)
        if "executable" in record:
            return bool(record["executable"])
        return bool(record.get("pytest_name")) and record.get("returncode") != 4

    @staticmethod
    def _validation_status(category, baseline_executable, baseline_passed,
                           post_executable, post_passed):
        if category == "fail_to_pass":
            if not baseline_executable or not post_executable:
                return "unresolved", False, True
            if baseline_passed:
                return "baseline_mismatch", False, True
            if post_passed:
                return "passed", True, True
            return "failed", False, True

        if category == "pass_to_pass":
            if not baseline_executable:
                return "unresolved", False, False
            if not baseline_passed:
                return "baseline_failed", False, False
            if not post_executable:
                return "harness_error", False, True
            if post_passed:
                return "passed", True, True
            return "regression", False, True

        if not post_executable:
            return "unresolved", False, False
        return ("passed", True, True) if post_passed else ("failed", False, True)

    @staticmethod
    def _validation_summary(validation):
        counts = {}
        required = []
        for record in validation.values():
            status = record["status"]
            counts[status] = counts.get(status, 0) + 1
            if record.get("counts_for_success", True):
                required.append(record)
        return {
            "contract_passed": bool(required) and all(
                record.get("passed", False) for record in required
            ),
            "required_count": len(required),
            "ignored_count": sum(
                1 for record in validation.values()
                if not record.get("counts_for_success", True)
            ),
            "ignored_unresolved_count": sum(
                1 for record in validation.values()
                if not record.get("counts_for_success", True)
                and record.get("status") == "unresolved"
            ),
            "ignored_baseline_failed_count": sum(
                1 for record in validation.values()
                if not record.get("counts_for_success", True)
                and record.get("status") == "baseline_failed"
            ),
            "status_counts": counts,
            "fail_to_pass_total": sum(
                1 for record in validation.values()
                if record.get("category") == "fail_to_pass"
            ),
            "fail_to_pass_passed": sum(
                1 for record in validation.values()
                if record.get("category") == "fail_to_pass"
                and record.get("status") == "passed"
            ),
            "pass_to_pass_regressions": sum(
                1 for record in validation.values()
                if record.get("category") == "pass_to_pass"
                and record.get("status") == "regression"
            ),
        }

    def _record_compile_output(self, info, action_name):
        result = getattr(self.docker_runner, "last_compile_result", None)
        if result is None:
            return None
        self.code_state["compile_output"] = result
        artifact_id = self._store_json_artifact(
            "compile_output", result, action_name=action_name
        )
        if artifact_id:
            self.code_state["compile_output_artifact_id"] = artifact_id
            info["compile_output_artifact_id"] = artifact_id
        return artifact_id

    def _record_test_execution_output(self, info, action_name):
        results = getattr(self.docker_runner, "last_test_results", None)
        if not results:
            return None
        self.code_state["test_execution_output"] = results
        artifact_id = self._store_json_artifact(
            "test_execution_output", results, action_name=action_name
        )
        if artifact_id:
            self.code_state["test_execution_output_artifact_id"] = artifact_id
            info["test_execution_output_artifact_id"] = artifact_id
        return artifact_id

    def _record_validation_output(self, info, action_name):
        validation = self.code_state.get("validation_results", {})
        if not validation:
            return None
        artifact_id = self._store_json_artifact(
            "validation_results", validation, action_name=action_name
        )
        if artifact_id:
            self.code_state["validation_results_artifact_id"] = artifact_id
            info["validation_results_artifact_id"] = artifact_id
        summary_id = self._store_json_artifact(
            "validation_summary",
            self.code_state.get("validation_summary", {}),
            action_name=action_name,
        )
        if summary_id:
            self.code_state["validation_summary_artifact_id"] = summary_id
            info["validation_summary_artifact_id"] = summary_id
        return artifact_id

    def get_state(self):
        """Return flat state vector for planning context."""
        return self._state.copy()

    def render(self):
        """Return a minimal 64x64 status image."""
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        n_tests = len(self.fail_to_pass_tests) + len(self.pass_to_pass_tests)
        if n_tests > 0:
            n_pass = sum(1 for v in self.test_results.values() if v)
            green = int(255 * n_pass / n_tests)
            img[:, :, 1] = green
        return img

    def is_success(self):
        """Check if all target tests pass."""
        summary = self.code_state.get("validation_summary")
        if summary is not None:
            return bool(summary.get("contract_passed", False))
        all_tests = self.fail_to_pass_tests + self.pass_to_pass_tests
        if not all_tests:
            return False
        return all(self.test_results.get(t, False) for t in all_tests)

    def close(self):
        """Clean up Docker containers if any."""
        if self.docker_runner:
            self.docker_runner.cleanup()

    # --- Private helpers ---

    def _get_obs(self):
        return self._state.copy()

    def _update_state_vector(self):
        self._state = np.zeros(self._obs_dim, dtype=np.float32)

        # File exists flags
        file_names = sorted(self.code_state.get("files", {}).keys())[:self.MAX_FILES]
        for i, fname in enumerate(file_names):
            if self.code_state["files"][fname].get("exists", False):
                self._state[i] = 1.0

        # Compiles flag
        offset = self.MAX_FILES
        self._state[offset] = 1.0 if self.code_state.get("compiles", False) else 0.0

        # Test pass flags
        offset += 1
        all_test_names = (self.fail_to_pass_tests + self.pass_to_pass_tests)[:self.MAX_TESTS]
        for i, tname in enumerate(all_test_names):
            self._state[offset + i] = 1.0 if self.test_results.get(tname, False) else 0.0

        # Belief certainty flag
        offset += self.MAX_TESTS
        if self.belief is not None and hasattr(self.belief, "is_certain"):
            self._state[offset] = 1.0 if self.belief.is_certain() else 0.0

    def _store_text_artifact(self, kind, text, action_name):
        if self.artifact_store is None:
            return None
        task_id = getattr(self.task, "instance_id", "unknown")
        return self.artifact_store.put_text(
            kind,
            text,
            metadata={"task_id": task_id, "action_name": action_name},
        )

    def _store_json_artifact(self, kind, payload, action_name):
        if self.artifact_store is None:
            return None
        task_id = getattr(self.task, "instance_id", "unknown")
        return self.artifact_store.put_json(
            kind,
            payload,
            metadata={"task_id": task_id, "action_name": action_name},
        )
