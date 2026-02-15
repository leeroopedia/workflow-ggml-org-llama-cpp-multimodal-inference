"""
Configuration management for multimodal inference.

Handles loading, validation, and merging of configuration from YAML files
and command-line arguments.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for the language model."""

    model_path: str = ""
    n_gpu_layers: int = -1
    use_mmap: bool = True
    use_mlock: bool = False
    hf_repo: str = ""


@dataclass
class ProjectorConfig:
    """Configuration for the multimodal projector (mmproj)."""

    mmproj_path: str = ""
    use_gpu: bool = True
    n_threads: int = 4
    media_marker: str = "<__media__>"
    image_min_tokens: int = 0
    image_max_tokens: int = 0
    warmup: bool = True


@dataclass
class ContextConfig:
    """Configuration for the inference context."""

    n_ctx: int = 4096
    n_batch: int = 2048
    n_threads: int = 4
    flash_attn: bool = False


@dataclass
class SamplingConfig:
    """Configuration for token sampling."""

    temperature: float = 0.1
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    seed: int = -1
    n_predict: int = 512


@dataclass
class InferenceConfig:
    """Top-level configuration for multimodal inference."""

    model: ModelConfig = field(default_factory=ModelConfig)
    projector: ProjectorConfig = field(default_factory=ProjectorConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    interactive: bool = False
    verbose: bool = False

    @classmethod
    def from_yaml(cls, path: str) -> "InferenceConfig":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            InferenceConfig instance populated from the YAML file.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
            yaml.YAMLError: If the YAML file is malformed.
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(config_path, "r") as f:
            data = yaml.safe_load(f) or {}

        config = cls()

        if "model" in data:
            config.model = ModelConfig(**data["model"])
        if "projector" in data:
            config.projector = ProjectorConfig(**data["projector"])
        if "context" in data:
            config.context = ContextConfig(**data["context"])
        if "sampling" in data:
            config.sampling = SamplingConfig(**data["sampling"])
        if "interactive" in data:
            config.interactive = data["interactive"]
        if "verbose" in data:
            config.verbose = data["verbose"]

        logger.info("Loaded configuration from %s", path)
        return config

    def validate(self) -> List[str]:
        """Validate the configuration and return a list of errors.

        Returns:
            List of error message strings. Empty if configuration is valid.
        """
        errors: List[str] = []

        if not self.model.model_path and not self.model.hf_repo:
            errors.append(
                "Either model.model_path or model.hf_repo must be specified"
            )

        if not self.projector.mmproj_path and not self.model.hf_repo:
            errors.append(
                "Either projector.mmproj_path or model.hf_repo must be specified"
            )

        if self.context.n_ctx < 512:
            errors.append(
                f"context.n_ctx must be >= 512, got {self.context.n_ctx}"
            )

        if self.sampling.temperature < 0:
            errors.append(
                f"sampling.temperature must be >= 0, got {self.sampling.temperature}"
            )

        if self.sampling.n_predict < -1:
            errors.append(
                f"sampling.n_predict must be >= -1, got {self.sampling.n_predict}"
            )

        return errors
