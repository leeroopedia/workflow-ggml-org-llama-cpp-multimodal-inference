"""
Multimodal inference predictor.

Orchestrates the complete multimodal inference pipeline: loading models,
preprocessing media, building prompts with interleaved text and media
tokens, and generating text responses.
"""

import logging
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

from llama_cpp import Llama

from src.media.image_processor import ImageProcessor
from src.models.model_loader import ModelLoader
from src.models.projector_loader import ProjectorLoader
from src.utils.config import InferenceConfig

logger = logging.getLogger(__name__)


class MultimodalPredictor:
    """End-to-end multimodal inference with text + images/audio.

    Combines a language model with a multimodal projector to process
    prompts that contain both text and media references. Supports
    single-turn and interactive multi-turn conversations.

    The predictor handles:
    - Loading both language model and multimodal projector
    - Preprocessing images (resize, format conversion)
    - Building chat messages with interleaved text and image content
    - Token generation with configurable sampling

    Example:
        >>> config = InferenceConfig.from_yaml("config/default.yaml")
        >>> predictor = MultimodalPredictor(config)
        >>> predictor.initialize()
        >>> response = predictor.predict(
        ...     prompt="Describe this image in detail.",
        ...     image_paths=["photo.jpg"],
        ... )
        >>> print(response)
    """

    def __init__(self, config: InferenceConfig):
        """Initialize the predictor with configuration.

        Args:
            config: Complete inference configuration specifying model paths,
                sampling parameters, and context settings.
        """
        self.config = config
        self.image_processor = ImageProcessor()
        self._model: Optional[Llama] = None
        self._chat_handler = None
        self._initialized = False

    def initialize(self) -> None:
        """Load models and prepare for inference.

        This must be called before predict() or predict_stream().

        Raises:
            ValueError: If configuration is invalid.
            FileNotFoundError: If model files are not found.
        """
        errors = self.config.validate()
        if errors:
            raise ValueError(
                "Invalid configuration:\n" + "\n".join(f"  - {e}" for e in errors)
            )

        # Load multimodal projector first (used as chat_handler for the model)
        logger.info("Step 1/2: Loading multimodal projector...")
        proj_loader = ProjectorLoader(
            mmproj_path=self.config.projector.mmproj_path,
            use_gpu=self.config.projector.use_gpu,
            n_threads=self.config.projector.n_threads,
            media_marker=self.config.projector.media_marker,
            verbose=self.config.verbose,
        )
        self._chat_handler = proj_loader.load()

        # Load language model with the chat handler
        logger.info("Step 2/2: Loading language model...")
        model_loader = ModelLoader(
            model_path=self.config.model.model_path,
            hf_repo=self.config.model.hf_repo,
            n_gpu_layers=self.config.model.n_gpu_layers,
            n_ctx=self.config.context.n_ctx,
            n_batch=self.config.context.n_batch,
            n_threads=self.config.context.n_threads,
            use_mmap=self.config.model.use_mmap,
            use_mlock=self.config.model.use_mlock,
            flash_attn=self.config.context.flash_attn,
            verbose=self.config.verbose,
        )
        self._model = model_loader.load()
        self._model.chat_handler = self._chat_handler

        self._initialized = True
        logger.info("Multimodal predictor initialized successfully")

    def _build_messages(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
    ) -> List[Dict]:
        """Build chat messages with interleaved text and image content.

        Constructs a message list compatible with the OpenAI chat format
        used by llama-cpp-python. Images are embedded as base64 data URIs.

        Args:
            prompt: The user's text prompt.
            image_paths: Optional list of image file paths to include.
            system_prompt: Optional system message to prepend.

        Returns:
            List of message dictionaries for the chat completion API.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # Build user message content
        content_parts = []

        # Add images first (they are typically placed before the text query)
        if image_paths:
            for img_path in image_paths:
                img = self.image_processor.load_from_file(img_path)
                data_uri = ImageProcessor.to_data_uri(img)
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": data_uri},
                })

        # Add text prompt
        content_parts.append({"type": "text", "text": prompt})

        messages.append({"role": "user", "content": content_parts})
        return messages

    def predict(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        **sampling_overrides,
    ) -> str:
        """Generate a complete response for a multimodal prompt.

        Args:
            prompt: Text prompt describing what to do with the media.
            image_paths: List of image file paths to include.
            system_prompt: Optional system instruction.
            **sampling_overrides: Override sampling parameters
                (temperature, top_k, top_p, max_tokens, seed).

        Returns:
            The generated text response.

        Raises:
            RuntimeError: If the predictor has not been initialized.
        """
        if not self._initialized:
            raise RuntimeError(
                "Predictor not initialized. Call initialize() first."
            )

        messages = self._build_messages(prompt, image_paths, system_prompt)

        # Merge sampling config with overrides
        temperature = sampling_overrides.get(
            "temperature", self.config.sampling.temperature
        )
        top_k = sampling_overrides.get("top_k", self.config.sampling.top_k)
        top_p = sampling_overrides.get("top_p", self.config.sampling.top_p)
        max_tokens = sampling_overrides.get(
            "max_tokens", self.config.sampling.n_predict
        )
        seed = sampling_overrides.get("seed", self.config.sampling.seed)
        if seed == -1:
            seed = None

        logger.info("Generating response (max_tokens=%d)...", max_tokens)

        result = self._model.create_chat_completion(
            messages=messages,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
        )

        response_text = result["choices"][0]["message"]["content"]
        usage = result.get("usage", {})
        logger.info(
            "Generation complete. Tokens: prompt=%s, completion=%s",
            usage.get("prompt_tokens", "?"),
            usage.get("completion_tokens", "?"),
        )
        return response_text

    def predict_stream(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        **sampling_overrides,
    ) -> Iterator[str]:
        """Generate a streaming response for a multimodal prompt.

        Yields text chunks as they are generated, enabling real-time output.

        Args:
            prompt: Text prompt.
            image_paths: List of image file paths.
            system_prompt: Optional system instruction.
            **sampling_overrides: Override sampling parameters.

        Yields:
            Text chunks as they are generated.

        Raises:
            RuntimeError: If the predictor has not been initialized.
        """
        if not self._initialized:
            raise RuntimeError(
                "Predictor not initialized. Call initialize() first."
            )

        messages = self._build_messages(prompt, image_paths, system_prompt)

        temperature = sampling_overrides.get(
            "temperature", self.config.sampling.temperature
        )
        top_k = sampling_overrides.get("top_k", self.config.sampling.top_k)
        top_p = sampling_overrides.get("top_p", self.config.sampling.top_p)
        max_tokens = sampling_overrides.get(
            "max_tokens", self.config.sampling.n_predict
        )
        seed = sampling_overrides.get("seed", self.config.sampling.seed)
        if seed == -1:
            seed = None

        logger.info("Starting streaming generation...")

        stream = self._model.create_chat_completion(
            messages=messages,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            stream=True,
        )

        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {})
            text = delta.get("content", "")
            if text:
                yield text
