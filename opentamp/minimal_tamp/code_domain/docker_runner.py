"""Docker-based test runner for SWE-bench tasks.

Manages isolated Docker containers for:
- Cloning repos at specific commits
- Applying test patches
- Applying agent-generated code patches
- Running pytest and collecting pass/fail results
- Checking syntax/compilation

Each SWE-bench task gets its own container. The container is reused
across actions within a single task and cleaned up when done.

Reads Docker settings from CodeDomainConfig.

Usage:
    from opentamp.minimal_tamp.code_domain.domain_config import CodeDomainConfig
    cfg = CodeDomainConfig.load()

    runner = DockerRunner(task, cfg.docker)
    runner.setup()
    results = runner.run_tests(["test_module::test_func"])
    runner.cleanup()
"""

import os
import shlex
import subprocess
import tempfile
import shutil
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass
class ExecutionResult:
    """Serializable record of one command run inside the task container."""

    command: str
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class DockerRunner:
    """Manages a Docker container for SWE-bench task execution.

    Lifecycle:
        1. __init__: store task + config
        2. setup(): clone repo, checkout commit, apply test patch, build container
        3. apply_patch(diff): apply agent's code fix
        4. check_syntax(): verify code parses
        5. run_tests(test_names): execute tests, return {name: bool}
        6. get_file_content(path): read a file from the repo
        7. list_files(directory): list files in the repo
        8. cleanup(): stop and remove the container
    """

    def __init__(self, task, docker_config=None):
        """
        Args:
            task: SWEBenchTask instance.
            docker_config: DockerConfig dataclass (from CodeDomainConfig).
        """
        self.task = task
        self.cfg = docker_config

        if self.cfg is None:
            from opentamp.minimal_tamp.code_domain.domain_config import DockerConfig
            self.cfg = DockerConfig()

        self.container_id = None
        self.repo_dir = None
        self._setup_done = False
        self.last_compile_result = None
        self.last_test_results = {}

    def setup(self):
        """Clone repo, checkout base commit, apply test patch, start container."""
        if self._setup_done:
            return

        try:
            self.repo_dir = os.path.join(
                tempfile.gettempdir(), "swebench_docker", self.task.instance_id
            )
            if os.path.isdir(self.repo_dir):
                shutil.rmtree(self.repo_dir)

            os.makedirs(os.path.dirname(self.repo_dir), exist_ok=True)

            repo_url = f"https://github.com/{self.task.repo}.git"
            subprocess.run(
                ["git", "clone", "--quiet", repo_url, self.repo_dir],
                check=True, capture_output=True,
            )
            subprocess.run(
                ["git", "-C", self.repo_dir, "checkout", "--quiet", self.task.base_commit],
                check=True, capture_output=True,
            )

            if self.task.test_patch:
                patch_path = os.path.join(self.repo_dir, "_test_patch.diff")
                with open(patch_path, "w") as f:
                    f.write(self.task.test_patch)
                subprocess.run(
                    ["git", "-C", self.repo_dir, "apply", "--allow-empty", patch_path],
                    check=True, capture_output=True,
                )
                os.remove(patch_path)

            self.task.repo_path = self.repo_dir

            image = self.cfg.swebench_image or self.cfg.base_image
            memory_flag = f"--memory={self.cfg.memory_limit}" if self.cfg.memory_limit else ""

            cmd = ["docker", "run", "-d", "--rm"]
            if memory_flag:
                cmd.append(memory_flag)
            cmd += [
                "-v", f"{self.repo_dir}:/workspace",
                "-w", "/workspace",
                image,
                "tail", "-f", "/dev/null",
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"Failed to start container: {result.stderr}")

            self.container_id = result.stdout.strip()[:12]

            # Start with network for dependency installation, then disconnect if requested.
            tools_result = self._exec(
                "python -m pip install pytest setuptools setuptools_scm wheel",
                timeout=max(self.cfg.timeout, 600),
            )
            if tools_result.returncode != 0:
                print(f"WARNING: pip install of build tools returned {tools_result.returncode}. "
                      f"stderr: {tools_result.stderr[:500]}")

            install_cmds = [
                "export SETUPTOOLS_SCM_PRETEND_VERSION=99.0.0 && python -m pip install -e '.[test]'",
                "export SETUPTOOLS_SCM_PRETEND_VERSION=99.0.0 && python -m pip install -e '.[dev]'",
                "export SETUPTOOLS_SCM_PRETEND_VERSION=99.0.0 && python -m pip install -e .",
                "python -m pip install -r requirements.txt",
                "python -m pip install -r requirements-dev.txt",
            ]
            last_err = ""
            for cmd in install_cmds:
                result = self._exec(cmd, timeout=max(self.cfg.timeout, 900))
                if result.returncode == 0:
                    break
                last_err = result.stderr
            else:
                print(f"WARNING: all pip install strategies failed for {self.task.instance_id}. "
                      f"Tests may fail with ModuleNotFoundError. Last stderr: {last_err[:500]}")

            if not self.cfg.network:
                subprocess.run(
                    ["docker", "network", "disconnect", "bridge", self.container_id],
                    capture_output=True,
                )

            self._setup_done = True
        except Exception:
            self.cleanup()
            raise

    def apply_patch(self, patch: str) -> bool:
        """Apply a unified diff patch to the repo.

        Tries strict git apply first, then falls back to fuzzy apply
        (--reject) and finally to a direct string replacement approach
        if the diff context lines don't match exactly.

        Args:
            patch: Unified diff string.

        Returns:
            True if patch applied (even partially) and code has no syntax errors.
        """
        self._ensure_setup()
        self.last_compile_result = None

        patch_path = os.path.join(self.repo_dir, "_agent_patch.diff")
        # Ensure patch ends with newline (git apply requires it)
        if patch and not patch.endswith("\n"):
            patch = patch + "\n"
        with open(patch_path, "w") as f:
            f.write(patch)

        # Run git apply on HOST (not in container) since repo is bind-mounted
        # and the slim container image may not have git installed.

        # Try strict apply first
        result = subprocess.run(
            ["git", "-C", self.repo_dir, "apply", patch_path],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            os.remove(patch_path)
            return self.check_syntax()

        # Try fuzzy apply (allows context mismatch)
        result = subprocess.run(
            ["git", "-C", self.repo_dir, "apply", "--3way", patch_path],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            os.remove(patch_path)
            return self.check_syntax()

        # Try with reject (partial apply)
        result = subprocess.run(
            ["git", "-C", self.repo_dir, "apply", "--reject", "--whitespace=fix", patch_path],
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            # Clean up .rej files
            for root, dirs, files in os.walk(self.repo_dir):
                for f in files:
                    if f.endswith(".rej"):
                        os.remove(os.path.join(root, f))
            os.remove(patch_path)
            return self.check_syntax()

        # Last resort: parse the diff and do direct string replacement
        applied = self._apply_patch_direct(patch)
        os.remove(patch_path)
        return applied and self.check_syntax()

    def check_syntax(self) -> bool:
        """Check if Python files in the repo parse without syntax errors.

        Returns:
            True if no syntax errors found.
        """
        self._ensure_setup()

        # Get changed files from host (git may not be in container)
        diff_result = subprocess.run(
            ["git", "-C", self.repo_dir, "diff", "--name-only", "HEAD"],
            capture_output=True, text=True,
        )
        py_files = [f for f in diff_result.stdout.strip().split("\n")
                     if f.endswith(".py")][:20]
        if not py_files:
            self.last_compile_result = asdict(ExecutionResult(
                command="python -m py_compile",
                returncode=0,
                stdout="No changed Python files.",
            ))
            return True

        files_str = " ".join(shlex.quote(f"/workspace/{f}") for f in py_files)
        cmd = f"python -m py_compile {files_str}"
        result = self._exec(cmd)
        self.last_compile_result = asdict(ExecutionResult(
            command=cmd,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            timed_out=result.returncode == 124,
        ))
        return result.returncode == 0

    def run_tests(self, test_names: List[str]) -> Dict[str, bool]:
        """Run specified tests and return results.

        Args:
            test_names: List of test identifiers (pytest format).

        Returns:
            Dict mapping test name to True (pass) or False (fail).
        """
        self._ensure_setup()

        if not test_names:
            self.last_test_results = {}
            return {}

        # Django's suite uses its own runner; plain pytest collects zero tests
        # for many SWE-bench Django labels.
        is_django = (
            os.path.isfile(os.path.join(self.repo_dir, "django", "__init__.py"))
            and os.path.isfile(os.path.join(self.repo_dir, "tests", "runtests.py"))
        )
        env_prefix = "export SETUPTOOLS_SCM_PRETEND_VERSION=99.0.0 && "

        results = {}
        self.last_test_results = {}
        for test_name in test_names:
            if is_django:
                pytest_name = self._to_django_test_label(test_name)
                if pytest_name:
                    cmd = (
                        f"{env_prefix}python tests/runtests.py --verbosity 1 "
                        f"{shlex.quote(pytest_name)}"
                    )
                    result = self._exec(cmd, timeout=self.cfg.timeout)
                else:
                    cmd = f"unresolved django test label: {test_name}"
                    result = subprocess.CompletedProcess(
                        args=cmd,
                        returncode=4,
                        stdout="",
                        stderr=f"Could not convert SWE-bench test name: {test_name}",
                    )
            else:
                # SWE-bench Django tests use format: "test_method (module.TestClass)"
                # Convert to pytest format: module.py::TestClass::test_method
                pytest_name = self._to_pytest_format(test_name)
                cmd = f"{env_prefix}python -m pytest {shlex.quote(pytest_name)} -x --tb=short"
                result = self._exec(cmd, timeout=self.cfg.timeout)
            passed = result.returncode == 0
            executable = bool(pytest_name) and result.returncode != 4
            results[test_name] = passed
            self.last_test_results[test_name] = {
                "test_name": test_name,
                "pytest_name": pytest_name,
                "command": cmd,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "timed_out": result.returncode == 124,
                "executable": executable,
                "passed": passed,
            }

        return results

    def current_diff(self) -> str:
        """Return the current cumulative git diff for official evaluation."""
        self._ensure_setup()
        result = subprocess.run(
            ["git", "-C", self.repo_dir, "diff", "--binary", "HEAD"],
            capture_output=True,
            text=True,
        )
        return result.stdout if result.returncode == 0 else ""

    def _to_django_test_label(self, test_name: str) -> Optional[str]:
        """Convert SWE-bench Django labels to tests/runtests.py labels."""
        import re

        if "::" in test_name:
            parts = test_name.split("::")
            module = parts[0]
            if module.startswith("tests/"):
                module = module[len("tests/"):]
            if module.endswith(".py"):
                module = module[:-3]
            module = module.replace("/", ".")
            return ".".join([module] + parts[1:])

        match = re.match(r'^(\w+)\s+\(([^)]+)\)$', test_name)
        if match:
            method = match.group(1)
            dotted = match.group(2)
            return f"{dotted}.{method}"

        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", test_name):
            return test_name

        return None

    def _to_pytest_format(self, test_name: str) -> str:
        """Convert SWE-bench test names to pytest format.

        SWE-bench uses:  test_method (module.path.TestClass)
        Pytest expects:  module/path.py::TestClass::test_method
        """
        # Already in pytest format (contains ::)
        if "::" in test_name:
            return test_name

        # Parse "test_method (module.path.TestClass)" format
        import re
        match = re.match(r'^(\w+)\s+\(([^)]+)\)$', test_name)
        if match:
            method = match.group(1)
            dotted = match.group(2)
            parts = dotted.rsplit('.', 1)
            if len(parts) == 2:
                module_path = parts[0].replace('.', '/')
                class_name = parts[1]
                return f"{module_path}.py::{class_name}::{method}"

        # Fallback: return as-is
        return test_name

    def get_file_content(self, file_path: str) -> str:
        """Read a file from the repo inside the container.

        Args:
            file_path: Relative path from repo root.

        Returns:
            File contents as string, or empty string if not found.
        """
        self._ensure_setup()
        result = self._exec(f"cat /workspace/{file_path} 2>/dev/null")
        if result.returncode != 0:
            return ""
        return result.stdout

    def list_files(self, directory: str = ".") -> List[str]:
        """List files in a directory inside the container.

        Args:
            directory: Relative path from repo root.

        Returns:
            List of file paths.
        """
        self._ensure_setup()
        result = self._exec(f"find /workspace/{directory} -type f -name '*.py' | head -200")
        if result.returncode != 0:
            return []
        return [
            line.replace("/workspace/", "")
            for line in result.stdout.strip().split("\n")
            if line.strip()
        ]

    def cleanup(self):
        """Stop and remove the container, clean up repo clone."""
        if self.container_id:
            subprocess.run(
                ["docker", "stop", self.container_id],
                capture_output=True,
            )
            self.container_id = None

        if self.repo_dir and os.path.isdir(self.repo_dir):
            shutil.rmtree(self.repo_dir, ignore_errors=True)
            self.repo_dir = None

        self._setup_done = False

    def _apply_patch_direct(self, patch: str) -> bool:
        """Fallback: parse diff hunks and apply via string replacement.

        Handles both modifications (has - and + lines) and pure additions
        (only + lines, uses context lines to find insertion point).
        """
        current_file = None
        hunks = []  # list of (file, context_before, old_lines, new_lines, context_after)
        context_before = []
        old_lines = []
        new_lines = []
        context_after = []
        in_additions = False  # track if we've seen + lines (to collect context_after)

        def _flush_hunk():
            if current_file and (old_lines or new_lines):
                hunks.append((
                    current_file,
                    list(context_before),
                    list(old_lines),
                    list(new_lines),
                    list(context_after),
                ))

        for line in patch.split("\n"):
            if line.startswith("--- a/"):
                current_file = line[6:].strip()
            elif line.startswith("+++ b/"):
                current_file = line[6:].strip()
            elif line.startswith("@@"):
                _flush_hunk()
                context_before = []
                old_lines = []
                new_lines = []
                context_after = []
                in_additions = False
            elif line.startswith("-") and not line.startswith("---"):
                old_lines.append(line[1:])
                in_additions = False
            elif line.startswith("+") and not line.startswith("+++"):
                new_lines.append(line[1:])
                in_additions = True
            elif line.startswith(" "):
                # Context line
                if in_additions or old_lines or new_lines:
                    context_after.append(line[1:])
                else:
                    context_before.append(line[1:])

        _flush_hunk()

        applied_any = False
        for file_path, ctx_before, olds, news, ctx_after in hunks:
            if olds:
                # Modification: replace old lines with new lines
                if self._replace_in_file(file_path, olds, news):
                    applied_any = True
            elif news and (ctx_before or ctx_after):
                # Pure addition: use context to find insertion point
                if self._insert_after_context(file_path, ctx_before, news):
                    applied_any = True

        return applied_any

    def _replace_in_file(self, file_path: str, old_lines: list, new_lines: list) -> bool:
        """Replace old_lines with new_lines in a file."""
        full_path = os.path.join(self.repo_dir, file_path)
        if not os.path.isfile(full_path):
            return False

        with open(full_path, "r") as f:
            content = f.read()

        old_text = "\n".join(old_lines)
        new_text = "\n".join(new_lines)

        if old_text in content:
            content = content.replace(old_text, new_text, 1)
            with open(full_path, "w") as f:
                f.write(content)
            return True

        # Try with stripped whitespace matching
        old_stripped = "\n".join(line.rstrip() for line in old_lines)
        content_lines = content.split("\n")
        content_stripped = "\n".join(line.rstrip() for line in content_lines)
        if old_stripped in content_stripped:
            content = content_stripped.replace(old_stripped, new_text, 1)
            with open(full_path, "w") as f:
                f.write(content)
            return True

        return False

    def _insert_after_context(self, file_path: str, context_before: list,
                               new_lines: list) -> bool:
        """Insert new_lines after the last context_before line in the file."""
        full_path = os.path.join(self.repo_dir, file_path)
        if not os.path.isfile(full_path):
            return False

        with open(full_path, "r") as f:
            lines = f.readlines()

        # Find the context_before sequence in the file
        if not context_before:
            return False

        # Use the last few context lines for matching (more unique)
        match_lines = context_before[-3:] if len(context_before) > 3 else context_before

        for i in range(len(lines)):
            matched = True
            for j, ctx_line in enumerate(match_lines):
                if i + j >= len(lines):
                    matched = False
                    break
                if lines[i + j].rstrip() != ctx_line.rstrip():
                    matched = False
                    break
            if matched:
                # new_lines come from a unified-diff hunk with the `+` prefix
                # stripped, so they already carry their intended indentation.
                insert_pos = i + len(match_lines)
                new_text = "".join(
                    line + "\n" if not line.endswith("\n") else line
                    for line in new_lines
                )
                lines.insert(insert_pos, new_text)
                with open(full_path, "w") as f:
                    f.writelines(lines)
                return True

        return False

    def _ensure_setup(self):
        if not self._setup_done:
            self.setup()

    def _exec(self, cmd: str, timeout: Optional[int] = None) -> subprocess.CompletedProcess:
        """Execute a command inside the Docker container."""
        timeout = timeout or self.cfg.timeout
        try:
            return subprocess.run(
                ["docker", "exec", self.container_id, "bash", "-c", cmd],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            # 124 is the conventional timeout exit code (GNU timeout)
            return subprocess.CompletedProcess(
                args=cmd, returncode=124,
                stdout="", stderr=f"Timeout after {timeout}s",
            )
