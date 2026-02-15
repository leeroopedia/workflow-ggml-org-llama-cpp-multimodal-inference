#!/usr/bin/env python3
"""
Interactive multimodal chat with llama.cpp GGUF models.

Start an interactive chat session where you can ask questions about images.
Supports loading new images during the conversation.

Usage:
    python scripts/interactive_chat.py \\
        --model-path models/llava-v1.5-7b.Q4_K_M.gguf \\
        --mmproj-path models/mmproj-llava-v1.5-7b-f16.gguf

Commands during chat:
    /image <path>   - Load a new image for the next prompt
    /clear          - Clear conversation history
    /quit or /exit  - Exit the chat
    /help           - Show available commands
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.predictor import MultimodalPredictor
from src.media.image_processor import ImageProcessor
from src.utils.config import InferenceConfig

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
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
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
        help="HuggingFace repo ID",
    )
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="GPU layers (-1 = all)",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=4096,
        help="Context window size",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Initial image to load",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        default=False,
        help="Verbose output",
    )
    return parser.parse_args()


def print_help():
    """Print available commands."""
    print("\nAvailable commands:")
    print("  /image <path>  - Load a new image")
    print("  /clear         - Clear conversation history")
    print("  /quit, /exit   - Exit the chat")
    print("  /help          - Show this help message")
    print()


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Build config
    if args.config:
        config = InferenceConfig.from_yaml(args.config)
    else:
        config = InferenceConfig()

    if args.model_path:
        config.model.model_path = args.model_path
    if args.mmproj_path:
        config.projector.mmproj_path = args.mmproj_path
    if args.hf_repo:
        config.model.hf_repo = args.hf_repo
    config.model.n_gpu_layers = args.n_gpu_layers
    config.context.n_ctx = args.n_ctx
    config.verbose = args.verbose
    config.interactive = True

    # Validate
    errors = config.validate()
    if errors:
        for err in errors:
            logger.error("Config error: %s", err)
        sys.exit(1)

    # Initialize
    predictor = MultimodalPredictor(config)
    logger.info("Initializing multimodal predictor...")
    predictor.initialize()

    current_images = []
    if args.image:
        if Path(args.image).exists():
            current_images.append(args.image)
            logger.info("Loaded initial image: %s", args.image)
        else:
            logger.warning("Initial image not found: %s", args.image)

    print("\n=== Multimodal Chat ===")
    print("Type your message and press Enter. Use /help for commands.\n")

    if current_images:
        print(f"[Image loaded: {current_images[0]}]")

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # Handle commands
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()

            if cmd in ("/quit", "/exit"):
                print("Goodbye!")
                break
            elif cmd == "/help":
                print_help()
                continue
            elif cmd == "/clear":
                current_images = []
                print("[Conversation cleared]")
                continue
            elif cmd == "/image":
                if len(parts) < 2:
                    print("Usage: /image <path>")
                    continue
                img_path = parts[1].strip()
                if Path(img_path).exists():
                    current_images = [img_path]
                    print(f"[Image loaded: {img_path}]")
                else:
                    print(f"[Image not found: {img_path}]")
                continue
            else:
                print(f"[Unknown command: {cmd}. Type /help for commands.]")
                continue

        # Generate response
        if not current_images:
            print("[No image loaded. Use /image <path> to load one.]")
            print("[Generating text-only response...]\n")

        image_paths = current_images if current_images else None

        try:
            for chunk in predictor.predict_stream(
                prompt=user_input,
                image_paths=image_paths,
            ):
                print(chunk, end="", flush=True)
            print()
        except Exception as e:
            logger.error("Generation failed: %s", e)
            print(f"\n[Error: {e}]")


if __name__ == "__main__":
    main()
