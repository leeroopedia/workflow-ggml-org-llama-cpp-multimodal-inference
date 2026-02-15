#!/usr/bin/env python3
"""
Download multimodal models from HuggingFace Hub.

Downloads both the language model and multimodal projector GGUF files
needed for multimodal inference.

Usage:
    # Download a specific model pair
    python scripts/download_models.py \\
        --repo "mys/ggml_llava-v1.5-7b" \\
        --output-dir models/

    # Download with specific filenames
    python scripts/download_models.py \\
        --repo "mys/ggml_llava-v1.5-7b" \\
        --model-file "ggml-model-q4_k.gguf" \\
        --mmproj-file "mmproj-model-f16.gguf" \\
        --output-dir models/

    # List available GGUF files in a repo
    python scripts/download_models.py \\
        --repo "mys/ggml_llava-v1.5-7b" \\
        --list-files
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.download import (
    download_model_from_hf,
    download_model_pair,
    find_mmproj_file,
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
    parser.add_argument(
        "--repo",
        type=str,
        required=True,
        help="HuggingFace repository ID (e.g., 'mys/ggml_llava-v1.5-7b')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory to save downloaded files (default: models/)",
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=None,
        help="Specific language model filename to download",
    )
    parser.add_argument(
        "--mmproj-file",
        type=str,
        default=None,
        help="Specific mmproj filename to download",
    )
    parser.add_argument(
        "--list-files",
        action="store_true",
        default=False,
        help="List available GGUF files in the repo and exit",
    )
    return parser.parse_args()


def list_gguf_files(repo_id: str) -> None:
    """List all GGUF files in a HuggingFace repo."""
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo_id)
    gguf_files = [f for f in files if f.endswith(".gguf")]

    if not gguf_files:
        print(f"No GGUF files found in {repo_id}")
        return

    print(f"\nGGUF files in {repo_id}:")
    print("-" * 60)
    for f in sorted(gguf_files):
        # Try to identify mmproj files
        name_lower = f.lower()
        tag = ""
        if any(p in name_lower for p in ["mmproj", "projector", "clip", "vision"]):
            tag = " [mmproj]"
        print(f"  {f}{tag}")
    print()


def main():
    args = parse_args()

    if args.list_files:
        list_gguf_files(args.repo)
        return

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading models from %s to %s", args.repo, args.output_dir)

    try:
        model_path, mmproj_path = download_model_pair(
            repo_id=args.repo,
            model_filename=args.model_file,
            mmproj_filename=args.mmproj_file,
            local_dir=str(output_dir),
        )
        print(f"\nDownload complete!")
        print(f"  Language model: {model_path}")
        print(f"  Projector:      {mmproj_path}")
        print(f"\nUsage:")
        print(f"  python scripts/run_inference.py \\")
        print(f"    --model-path {model_path} \\")
        print(f"    --mmproj-path {mmproj_path} \\")
        print(f"    --image <your_image.jpg> \\")
        print(f'    --prompt "Describe this image."')
    except Exception as e:
        logger.error("Download failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
