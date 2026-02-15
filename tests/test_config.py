"""Tests for configuration loading and validation."""

import os
import tempfile

import pytest
import yaml

from src.utils.config import (
    ContextConfig,
    InferenceConfig,
    ModelConfig,
    ProjectorConfig,
    SamplingConfig,
)


class TestInferenceConfig:
    """Tests for InferenceConfig."""

    def test_default_config(self):
        """Default configuration should have sensible defaults."""
        config = InferenceConfig()
        assert config.context.n_ctx == 4096
        assert config.sampling.temperature == 0.1
        assert config.sampling.n_predict == 512
        assert config.interactive is False

    def test_validate_missing_model(self):
        """Validation should fail when no model path is provided."""
        config = InferenceConfig()
        errors = config.validate()
        assert len(errors) > 0
        assert any("model_path" in e or "hf_repo" in e for e in errors)

    def test_validate_with_model_path(self):
        """Validation should pass with model and mmproj paths set."""
        config = InferenceConfig()
        config.model.model_path = "/path/to/model.gguf"
        config.projector.mmproj_path = "/path/to/mmproj.gguf"
        errors = config.validate()
        assert len(errors) == 0

    def test_validate_with_hf_repo(self):
        """Validation should pass with HF repo set."""
        config = InferenceConfig()
        config.model.hf_repo = "user/model"
        errors = config.validate()
        assert len(errors) == 0

    def test_validate_bad_context_size(self):
        """Validation should fail with too-small context."""
        config = InferenceConfig()
        config.model.model_path = "/path/to/model.gguf"
        config.projector.mmproj_path = "/path/to/mmproj.gguf"
        config.context.n_ctx = 128
        errors = config.validate()
        assert any("n_ctx" in e for e in errors)

    def test_validate_negative_temperature(self):
        """Validation should fail with negative temperature."""
        config = InferenceConfig()
        config.model.model_path = "/path/to/model.gguf"
        config.projector.mmproj_path = "/path/to/mmproj.gguf"
        config.sampling.temperature = -0.5
        errors = config.validate()
        assert any("temperature" in e for e in errors)

    def test_from_yaml(self):
        """Configuration should load correctly from YAML."""
        yaml_data = {
            "model": {"model_path": "/tmp/model.gguf", "n_gpu_layers": 10},
            "projector": {"mmproj_path": "/tmp/mmproj.gguf"},
            "context": {"n_ctx": 8192},
            "sampling": {"temperature": 0.5, "n_predict": 1024},
            "interactive": True,
        }
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(yaml_data, f)
            f.flush()
            config = InferenceConfig.from_yaml(f.name)

        os.unlink(f.name)

        assert config.model.model_path == "/tmp/model.gguf"
        assert config.model.n_gpu_layers == 10
        assert config.projector.mmproj_path == "/tmp/mmproj.gguf"
        assert config.context.n_ctx == 8192
        assert config.sampling.temperature == 0.5
        assert config.sampling.n_predict == 1024
        assert config.interactive is True

    def test_from_yaml_missing_file(self):
        """Loading from a nonexistent YAML should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            InferenceConfig.from_yaml("/nonexistent/config.yaml")


class TestModelConfig:
    """Tests for ModelConfig defaults."""

    def test_defaults(self):
        config = ModelConfig()
        assert config.model_path == ""
        assert config.n_gpu_layers == -1
        assert config.use_mmap is True


class TestSamplingConfig:
    """Tests for SamplingConfig defaults."""

    def test_defaults(self):
        config = SamplingConfig()
        assert config.temperature == 0.1
        assert config.top_k == 40
        assert config.top_p == 0.95
        assert config.seed == -1
