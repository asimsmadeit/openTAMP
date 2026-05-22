"""Configuration loader for the code domain.

Reads config.yaml and resolves API keys from env vars.
All components (CodeEnv, LLM backend, Docker runner, DeepEval predicates)
read their settings from CodeDomainConfig.

Usage:
    cfg = CodeDomainConfig.load()        # loads default config.yaml
    cfg = CodeDomainConfig.load("path/to/custom.yaml")

    # Access settings
    cfg.llm.api_key       # resolved from env var if empty in yaml
    cfg.docker.enabled    # bool
    cfg.dataset.name      # HuggingFace dataset name
"""

import os
import yaml
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LLMConfig:
    provider: str = "anthropic"
    model: str = "claude-sonnet-4-20250514"
    api_key: str = ""
    api_key_env_var: str = "ANTHROPIC_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 4096

    def resolve_api_key(self) -> str:
        """Return api_key if set, otherwise read from env var."""
        if self.api_key:
            return self.api_key
        return os.environ.get(self.api_key_env_var, "")


@dataclass
class DeepEvalConfig:
    provider: str = "openai"
    model: str = "gpt-4o"
    api_key: str = ""
    api_key_env_var: str = "OPENAI_API_KEY"
    threshold: float = 0.7

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        return os.environ.get(self.api_key_env_var, "")


@dataclass
class DockerConfig:
    enabled: bool = True
    base_image: str = "python:3.10-slim"
    swebench_image: str = ""
    timeout: int = 120
    memory_limit: str = "4g"
    network: bool = False


@dataclass
class DatasetConfig:
    name: str = "princeton-nlp/SWE-bench_Lite"
    split: str = "test"
    limit: Optional[int] = None
    workdir: str = "/tmp/swebench"
    cache_repos: bool = True


@dataclass
class PlanningConfig:
    num_plans: int = 5
    max_retries: int = 3
    save_gifs: bool = False


@dataclass
class TrainingConfig:
    task_param_dim: int = 128
    batch_size: int = 64
    learning_rate: float = 0.001
    max_iterations: int = 20000


@dataclass
class SamplerConfig:
    source_suffixes: tuple = (
        ".py", ".js", ".ts", ".java", ".go", ".rs", ".c", ".cpp", ".h",
    )
    skip_dirs: tuple = (
        ".git", "__pycache__", "node_modules", "venv", ".venv", "env",
        ".eggs", "build", "dist",
    )
    stopwords: tuple = (
        "the", "and", "for", "with", "that", "this", "from", "into", "when",
        "where", "there", "their", "would", "should", "could", "have", "has",
        "not", "but", "are", "was", "were", "been", "being", "than", "then",
        "what", "which", "while", "about", "after", "before", "between",
        "test", "tests", "bug", "fix", "issue", "error", "fail", "fails",
        "failure", "pass", "passes", "all", "any", "can", "called",
        "calling", "assert", "equal", "equals", "message", "allowed",
        "disallowed", "simple", "built", "did", "does", "due", "existing",
        "description", "documentation", "mention", "mentions", "probably",
        "sequence", "system", "systems", "python", "github", "tracker",
        "configured", "explicitly", "find", "found", "file", "files",
    )
    localization_max_candidates: int = 20
    candidate_context_chars: int = 2000
    repair_context_chars: int = 2500
    related_snippet_max_files: int = 8
    related_snippet_chars: int = 1200

    def __post_init__(self):
        self.source_suffixes = tuple(self.source_suffixes)
        self.skip_dirs = tuple(self.skip_dirs)
        self.stopwords = tuple(self.stopwords)


@dataclass
class PathsConfig:
    domain_file: str = "opentamp/minimal_tamp/code_domain/code_meta.json"
    acts_file: str = "opentamp/minimal_tamp/code_domain/code_acts.json"
    problem_file: str = "opentamp/minimal_tamp/code_domain/code_prob.json"
    experiment_logs: str = "experiment_logs"


@dataclass
class CodeDomainConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    deepeval: DeepEvalConfig = field(default_factory=DeepEvalConfig)
    docker: DockerConfig = field(default_factory=DockerConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    @classmethod
    def load(cls, path: Optional[str] = None) -> "CodeDomainConfig":
        """Load config from YAML file.

        Args:
            path: Path to YAML file. If None, uses the default
                  config.yaml next to this module.

        Returns:
            CodeDomainConfig with all fields populated.
        """
        if path is None:
            path = os.path.join(os.path.dirname(__file__), "config.yaml")

        if not os.path.isfile(path):
            return cls()

        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        cfg = cls()

        if "llm" in raw:
            cfg.llm = _fill_dataclass(LLMConfig, raw["llm"])
        if "deepeval" in raw:
            cfg.deepeval = _fill_dataclass(DeepEvalConfig, raw["deepeval"])
        if "docker" in raw:
            cfg.docker = _fill_dataclass(DockerConfig, raw["docker"])
        if "dataset" in raw:
            cfg.dataset = _fill_dataclass(DatasetConfig, raw["dataset"])
        if "planning" in raw:
            cfg.planning = _fill_dataclass(PlanningConfig, raw["planning"])
        if "training" in raw:
            cfg.training = _fill_dataclass(TrainingConfig, raw["training"])
        if "sampler" in raw:
            cfg.sampler = _fill_dataclass(SamplerConfig, raw["sampler"])
        if "paths" in raw:
            cfg.paths = _fill_dataclass(PathsConfig, raw["paths"])

        return cfg

    def validate(self) -> list:
        """Check config for missing required values. Returns list of warnings."""
        warnings = []

        if not self.llm.resolve_api_key():
            warnings.append(
                f"LLM API key not set. Set {self.llm.api_key_env_var} env var "
                f"or llm.api_key in config.yaml"
            )

        if not self.deepeval.resolve_api_key():
            warnings.append(
                f"DeepEval API key not set. Set {self.deepeval.api_key_env_var} env var "
                f"or deepeval.api_key in config.yaml"
            )

        if self.docker.enabled:
            import shutil
            if not shutil.which("docker"):
                warnings.append("Docker enabled but 'docker' not found on PATH")

        return warnings


def _fill_dataclass(cls, data: dict):
    """Create a dataclass instance from a dict, ignoring unknown keys."""
    valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)
