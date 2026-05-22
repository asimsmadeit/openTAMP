"""LLM backend for fault localization and patch generation.

Supports Anthropic (Claude) and OpenAI providers. The planner decides
WHAT to do (localize, then repair, then validate). The LLM decides
HOW (which file to target, what patch to generate).

Reads settings from CodeDomainConfig.llm.

Usage:
    from opentamp.minimal_tamp.code_domain.domain_config import CodeDomainConfig
    cfg = CodeDomainConfig.load()
    backend = LLMBackend(cfg.llm)

    files = backend.localize(user_request="Fix the login bug", repo_path="/tmp/repo")
    patch = backend.repair(user_request="...", file_path="auth.py", file_content="...", repo_path="/tmp/repo")
"""

import os
import json
import re
from typing import List, Dict, Optional


class LLMBackend:
    """Interface to LLM for code operations.

    Separates LLM usage from the planner. Provider is configured
    via CodeDomainConfig.llm (anthropic or openai).
    """

    def __init__(self, llm_config=None):
        """
        Args:
            llm_config: LLMConfig dataclass (from CodeDomainConfig).
        """
        if llm_config is None:
            from opentamp.minimal_tamp.code_domain.domain_config import LLMConfig
            llm_config = LLMConfig()

        self.cfg = llm_config
        self.provider = llm_config.provider
        self.model = llm_config.model
        self.api_key = llm_config.resolve_api_key()
        self._client = None

    def _get_client(self):
        """Lazy-init the API client."""
        if self._client is not None:
            return self._client

        if not self.api_key:
            raise ValueError(
                f"No API key for {self.provider}. Set {self.cfg.api_key_env_var} "
                f"env var or llm.api_key in config.yaml"
            )

        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=self.api_key)

        elif self.provider == "openai":
            import openai
            self._client = openai.OpenAI(api_key=self.api_key)

        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

        return self._client

    def localize(self, user_request: str, repo_path: str = "",
                 localization_context: Optional[List[Dict]] = None,
                 test_names: Optional[List[str]] = None,
                 **kwargs) -> List[Dict]:
        """Fault localization: find files likely related to the bug.

        Args:
            user_request: Issue description.
            repo_path: Path to repo root (for file listing context).

        Returns:
            List of {"file": str, "confidence": float, "reason": str}
        """
        # Build file tree for context
        file_tree = self._get_file_tree(repo_path) if repo_path else ""
        ranked_context = _format_localization_context(localization_context)
        tests = "\n".join(test_names or []) or "(none provided)"

        prompt = f"""You are a fault localization expert. Given a bug report, target tests, a repository file tree, and a ranked lexical scan, identify the implementation files most likely to need changes.

Bug report:
{user_request}

Target tests:
{tests}

Ranked candidate files from repository scan:
{ranked_context}

Repository file tree:
{file_tree}

Return a JSON array of objects, each with:
- "file": the file path relative to repo root
- "confidence": float 0-1 (how likely this file needs changes)
- "reason": one sentence explaining why

Prefer implementation/source files over tests unless the bug report explicitly asks to change tests.
Use exact file paths from the ranked candidate list when they look relevant.
Return ONLY the JSON array, no other text. Order by confidence descending. Return at most 5 files."""

        response_text = self._call_llm(prompt)
        return self._parse_json_list(response_text)

    def repair(self, user_request: str, file_path: str,
               file_content: str = "", repo_path: str = "",
               repair_context: Optional[Dict] = None, **kwargs) -> str:
        """Generate a unified diff patch to fix the bug.

        Args:
            user_request: Issue description.
            file_path: File to modify.
            file_content: Current file content.
            repo_path: Repo root path.

        Returns:
            Unified diff string.
        """
        if not file_content and repo_path and file_path:
            full_path = os.path.join(repo_path, file_path)
            if os.path.isfile(full_path):
                with open(full_path) as f:
                    file_content = f.read()

        context_text = _format_repair_context(repair_context)

        prompt = f"""You are a software engineer fixing a bug. Generate a unified diff patch.

Bug report:
{user_request}

Failing test and execution context:
{context_text}

File: {file_path}
Current content:
```
{file_content}
```

Generate a unified diff (--- a/... +++ b/... format) that fixes the bug.
The diff must only modify this file: {file_path}
Use the failing test assertion, traceback, and source snippet as the primary evidence.
Return ONLY the diff, no other text or markdown fences."""

        return _strip_markdown_fences(self._call_llm(prompt))

    def analyze_failure(self, user_request: str, file_path: str,
                        file_content: str = "", repo_path: str = "",
                        repair_context: Optional[Dict] = None,
                        **kwargs) -> Dict:
        """Analyze why the previous patch failed before retrying repair."""
        context_text = _format_repair_context(repair_context)
        prompt = f"""You are reviewing a failed code repair attempt before the next patch.

Bug report:
{user_request}

Current repair target: {file_path}

Failure and repository context:
{context_text}

Current target file content:
```
{_compact_text(file_content, max_chars=5000)}
```

Return ONLY a JSON object with these keys:
- "summary": brief diagnosis of the failing behavior
- "mistake": what the previous patch misunderstood
- "next_action": one of "retry_same_file" or "switch_file"
- "target_file": repo-relative source file to modify next
- "instructions": concrete guidance for the next patch

If a setting/constant/default is defined in another source file, prefer "switch_file"
to that file. Do not choose a test file as target_file."""

        return _parse_json_object(self._call_llm(prompt))

    def _call_llm(self, prompt: str) -> str:
        """Send a prompt to the configured LLM and return the response text."""
        client = self._get_client()

        if self.provider == "anthropic":
            response = client.messages.create(
                model=self.model,
                max_tokens=self.cfg.max_tokens,
                temperature=self.cfg.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text

        elif self.provider == "openai":
            response = client.chat.completions.create(
                model=self.model,
                max_tokens=self.cfg.max_tokens,
                temperature=self.cfg.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content

        raise ValueError(f"Unknown provider: {self.provider}")

    def _get_file_tree(self, repo_path: str, max_files: int = 200) -> str:
        """Build a file tree string from the repo for context."""
        if not repo_path or not os.path.isdir(repo_path):
            return "(no repo path available)"

        files = []
        for root, dirs, filenames in os.walk(repo_path):
            # Skip hidden dirs and common non-source dirs
            dirs[:] = [
                d for d in dirs
                if not d.startswith(".") and d not in (
                    "__pycache__", "node_modules", ".git", "venv", ".venv",
                    "env", ".eggs", "*.egg-info",
                )
            ]
            for fname in filenames:
                if fname.endswith((".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h")):
                    rel = os.path.relpath(os.path.join(root, fname), repo_path)
                    files.append(rel)
                    if len(files) >= max_files:
                        break
            if len(files) >= max_files:
                break

        return "\n".join(sorted(files))

    def _parse_json_list(self, text: str) -> List[Dict]:
        """Parse a JSON array from LLM response, handling markdown fences."""
        text = text.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [line for line in lines if not line.strip().startswith("```")]
            text = "\n".join(lines)

        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return parsed
            return [parsed]
        except json.JSONDecodeError:
            return [{"file": "unknown", "confidence": 0.5, "reason": f"Failed to parse: {text[:100]}"}]


def _strip_markdown_fences(text: str) -> str:
    """Return fenced code content without markdown wrapper lines."""
    text = (text or "").strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _format_localization_context(context):
    if not context:
        return "(no ranked candidates available)"
    lines = []
    for idx, item in enumerate(context[:20], start=1):
        path = item.get("file", "")
        score = item.get("score", 0.0)
        reason = item.get("reason", "")
        excerpt = _compact_text(item.get("excerpt", ""), max_chars=700)
        lines.append(f"{idx}. {path} (score={score:.2f})")
        if reason:
            lines.append(f"   why: {reason}")
        if excerpt:
            lines.append(f"   excerpt: {excerpt}")
    return "\n".join(lines)


def _format_repair_context(context):
    if not context:
        return "(no failing test context available)"

    lines = []
    target_tests = context.get("target_tests") or []
    if target_tests:
        lines.append("Target tests:")
        lines.extend(f"- {name}" for name in target_tests[:5])

    summary = context.get("validation_summary") or {}
    if summary:
        lines.append("")
        lines.append(f"Validation summary: {json.dumps(summary, sort_keys=True)}")

    analysis = context.get("failure_analysis") or {}
    if analysis:
        lines.append("")
        lines.append("Failure analysis:")
        for key in ("summary", "mistake", "next_action", "target_file", "instructions"):
            if analysis.get(key):
                lines.append(f"- {key}: {analysis.get(key)}")

    failing_tests = context.get("failing_tests") or []
    if failing_tests:
        lines.append("")
        lines.append("Execution records:")
        for record in failing_tests[:5]:
            lines.append(f"- {record.get('test_name')}")
            if record.get("status"):
                lines.append(f"  status: {record.get('status')}")
            if record.get("pytest_name"):
                lines.append(f"  pytest: {record.get('pytest_name')}")
            _append_execution_record(lines, "baseline", record.get("baseline") or {})
            _append_execution_record(lines, "post_patch", record.get("post_patch") or {})

    snippets = context.get("test_snippets") or []
    if snippets:
        lines.append("")
        lines.append("Relevant test source:")
        for snippet in snippets[:3]:
            lines.append(f"- {snippet.get('path')} for {snippet.get('test_name')}")
            lines.append("```")
            lines.append(_compact_text(snippet.get("snippet", ""), max_chars=2200))
            lines.append("```")

    related = context.get("related_snippets") or []
    if related:
        lines.append("")
        lines.append("Related identifier hits in source files:")
        for item in related[:8]:
            identifiers = ", ".join(item.get("identifiers") or [])
            assignment = " assignment" if item.get("assignment_match") else ""
            lines.append(f"- {item.get('file')} ({identifiers}){assignment}")
            lines.append("```")
            lines.append(_compact_text(item.get("snippet", ""), max_chars=1200))
            lines.append("```")

    patches = context.get("previous_patches") or []
    if patches:
        lines.append("")
        lines.append("Rejected patch attempts:")
        for idx, patch in enumerate(patches[-3:], start=1):
            lines.append(f"Patch {idx}:")
            lines.append("```diff")
            lines.append(_compact_text(patch, max_chars=1600))
            lines.append("```")

    return "\n".join(lines) if lines else "(no failing test context available)"


def _append_execution_record(lines, label, record):
    if not record:
        return
    lines.append(f"  {label}: returncode={record.get('returncode')}")
    if record.get("stdout"):
        lines.append(f"  {label} stdout:")
        lines.append(_compact_text(record.get("stdout", ""), max_chars=1800))
    if record.get("stderr"):
        lines.append(f"  {label} stderr:")
        lines.append(_compact_text(record.get("stderr", ""), max_chars=1800))


def _compact_text(text, max_chars=700):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " ..."


def _parse_json_object(text):
    text = _strip_markdown_fences(text or "")
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
