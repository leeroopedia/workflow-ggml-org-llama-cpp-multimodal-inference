#!/usr/bin/env python3
"""
Multimodal inference with llama.cpp GGUF models.

Run inference on text + image prompts using a GGUF language model
and a CLIP-based multimodal projector.

Usage:
    # Basic image description
    python scripts/run_inference.py \\
        --model-path models/llava-v1.5-7b.Q4_K_M.gguf \\
        --mmproj-path models/mmproj-llava-v1.5-7b-f16.gguf \\
        --image photo.jpg \\
        --prompt "Describe this image in detail."

    # Using a config file
    python scripts/run_inference.py \\
        --config config/default.yaml \\
        --image photo.jpg \\
        --prompt "What objects are in this image?"

    # Multiple images
    python scripts/run_inference.py \\
        --model-path models/model.gguf \\
        --mmproj-path models/mmproj.gguf \\
        --image img1.jpg --image img2.jpg \\
        --prompt "Compare these two images."

    # Streaming output
    python scripts/run_inference.py \\
        --model-path models/model.gguf \\
        --mmproj-path models/mmproj.gguf \\
        --image photo.jpg \\
        --prompt "Describe this image." \\
        --stream
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.predictor import MultimodalPredictor
from src.utils.config import (
    ContextConfig,
    InferenceConfig,
    ModelConfig,
    ProjectorConfig,
    SamplingConfig,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )

    # Model paths
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to GGUF language model",
    )
    parser.add_argument(
        "--mmproj-path",
        type=str,
        default=None,
        help="Path to multimodal projector GGUF",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="HuggingFace repo ID (alternative to local paths)",
    )

    # Input
    parser.add_argument(
        "--image",
        type=str,
        action="append",
        default=[],
        help="Path to image file (can be specified multiple times)",
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        required=True,
        help="Text prompt for the model",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="System prompt to prepend",
    )

    # Model parameters
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=None,
        help="Number of layers to offload to GPU (-1 = all)",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=None,
        help="Context window size",
    )
    parser.add_argument(
        "--n-batch",
        type=int,
        default=None,
        help="Batch size for prompt processing",
    )
    parser.add_argument(
        "--flash-attn",
        action="store_true",
        default=False,
        help="Enable flash attention",
    )

    # Sampling parameters
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=None,
        help="Sampling temperature (0 = greedy)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Top-p (nucleus) sampling",
    )
    parser.add_argument(
        "--max-tokens", "-n",
        type=int,
        default=None,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (-1 = random)",
    )

    # Output options
    parser.add_argument(
        "--stream",
        action="store_true",
        default=False,
        help="Stream output tokens as they are generated",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Enable verbose logging",
    )

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> InferenceConfig:
    """Build an InferenceConfig from CLI arguments, optionally loading a YAML base."""
    if args.config:
        config = InferenceConfig.from_yaml(args.config)
    else:
        config = InferenceConfig()

    # Override with CLI arguments (CLI takes precedence)
    if args.model_path:
        config.model.model_path = args.model_path
    if args.mmproj_path:
        config.projector.mmproj_path = args.mmproj_path
    if args.hf_repo:
        config.model.hf_repo = args.hf_repo
    if args.n_gpu_layers is not None:
        config.model.n_gpu_layers = args.n_gpu_layers
    if args.n_ctx is not None:
        config.context.n_ctx = args.n_ctx
    if args.n_batch is not None:
        config.context.n_batch = args.n_batch
    if args.flash_attn:
        config.context.flash_attn = True
    if args.temperature is not None:
        config.sampling.temperature = args.temperature
    if args.top_k is not None:
        config.sampling.top_k = args.top_k
    if args.top_p is not None:
        config.sampling.top_p = args.top_p
    if args.max_tokens is not None:
        config.sampling.n_predict = args.max_tokens
    if args.seed is not None:
        config.sampling.seed = args.seed
    if args.verbose:
        config.verbose = True

    return config


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = build_config(args)

    # Validate configuration
    errors = config.validate()
    if errors:
        logger.error("Configuration errors:")
        for err in errors:
            logger.error("  - %s", err)
        sys.exit(1)

    # Validate that at least one image is provided
    if not args.image:
        logger.error("At least one --image must be specified")
        sys.exit(1)

    # Validate image paths
    for img_path in args.image:
        if not Path(img_path).exists():
            logger.error("Image file not found: %s", img_path)
            sys.exit(1)

    # Initialize predictor
    predictor = MultimodalPredictor(config)
    logger.info("Initializing multimodal predictor...")
    predictor.initialize()

    # Run inference
    if args.stream:
        logger.info("Generating response (streaming)...")
        print()  # Blank line before output
        for chunk in predictor.predict_stream(
            prompt=args.prompt,
            image_paths=args.image,
            system_prompt=args.system_prompt,
        ):
            print(chunk, end="", flush=True)
        print()  # Newline at end
    else:
        logger.info("Generating response...")
        response = predictor.predict(
            prompt=args.prompt,
            image_paths=args.image,
            system_prompt=args.system_prompt,
        )
        print()
        print(response)

    logger.info("Done.")


if __name__ == "__main__":
    main()
