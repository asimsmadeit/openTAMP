"""Patch validation helpers for code-domain repair outputs."""

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class PatchValidationResult:
    """Result of checking an LLM-produced patch before execution."""

    valid: bool
    stage: str
    reason: str = ""
    normalized_patch: str = ""
    returncode: Optional[int] = None
    stdout: str = ""
    stderr: str = ""

    def to_dict(self):
        return asdict(self)


def validate_repair_patch(patch, repo_path=None) -> PatchValidationResult:
    """Validate that patch is a syntactically valid, applicable unified diff."""
    normalized = _normalize_patch_text(patch)
    if not normalized.strip():
        return PatchValidationResult(
            valid=False,
            stage="syntax",
            reason="empty patch",
            normalized_patch=normalized,
        )

    syntax_error = _unified_diff_syntax_error(normalized)
    if syntax_error:
        return PatchValidationResult(
            valid=False,
            stage="syntax",
            reason=syntax_error,
            normalized_patch=normalized,
        )

    if repo_path and os.path.isdir(repo_path) and shutil.which("git"):
        return _git_apply_check(normalized, repo_path)

    return PatchValidationResult(
        valid=True,
        stage="syntax",
        normalized_patch=normalized,
    )


def _normalize_patch_text(patch):
    text = str(patch or "").strip()
    fence = re.match(r"^```(?:diff|patch)?\s*(.*?)\s*```$", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    return text + "\n" if text and not text.endswith("\n") else text


def _unified_diff_syntax_error(patch):
    lines = patch.splitlines()
    if not any(line.startswith("--- ") for line in lines):
        return "missing old-file header"
    if not any(line.startswith("+++ ") for line in lines):
        return "missing new-file header"
    if not any(line.startswith("@@ ") or line.startswith("@@") for line in lines):
        return "missing hunk header"

    in_hunk = False
    seen_change = False
    for line_no, line in enumerate(lines, start=1):
        if line.startswith(("diff --git ", "index ", "new file mode ", "deleted file mode ")):
            in_hunk = False
            continue
        if line.startswith("--- ") or line.startswith("+++ "):
            in_hunk = False
            continue
        if line.startswith("@@"):
            if line != "@@" and not re.match(
                r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", line
            ):
                return f"malformed hunk header at line {line_no}"
            in_hunk = True
            continue
        if not in_hunk:
            continue
        if line.startswith(("\\ No newline at end of file", " ", "+", "-")):
            if line.startswith(("+", "-")):
                seen_change = True
            continue
        return (
            f"malformed hunk line at line {line_no}: "
            "hunk lines must start with space, '+', or '-'"
        )

    if not seen_change:
        return "patch contains no changed hunk lines"
    return ""


def _git_apply_check(patch, repo_path):
    fd, patch_path = tempfile.mkstemp(prefix="opentamp_patch_", suffix=".diff")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(patch)
        result = subprocess.run(
            ["git", "-C", repo_path, "apply", "--check", patch_path],
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            return PatchValidationResult(
                valid=True,
                stage="apply_check",
                normalized_patch=patch,
                returncode=0,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        return PatchValidationResult(
            valid=False,
            stage="apply_check",
            reason=(result.stderr or result.stdout or "git apply --check failed").strip(),
            normalized_patch=patch,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
    finally:
        try:
            os.remove(patch_path)
        except OSError:
            pass
