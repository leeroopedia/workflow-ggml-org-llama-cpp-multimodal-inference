"""
Model downloading utilities for HuggingFace Hub.

Provides functions to download GGUF model files and multimodal projectors
from HuggingFace repositories.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


def download_model_from_hf(
    repo_id: str,
    filename: Optional[str] = None,
    local_dir: Optional[str] = None,
) -> str:
    """Download a GGUF model file from HuggingFace Hub.

    Args:
        repo_id: HuggingFace repository ID (e.g., 'user/model-name').
        filename: Specific filename to download. If None, downloads the first
            GGUF file found.
        local_dir: Local directory to save the file. Defaults to HF cache.

    Returns:
        Path to the downloaded file.

    Raises:
        ImportError: If huggingface_hub is not installed.
        ValueError: If no GGUF files are found in the repository.
    """
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError:
        raise ImportError(
            "huggingface_hub is required for downloading models. "
            "Install it with: pip install huggingface_hub"
        )

    if filename is None:
        logger.info("Scanning repository %s for GGUF files...", repo_id)
        files = list_repo_files(repo_id)
        gguf_files = [f for f in files if f.endswith(".gguf")]
        if not gguf_files:
            raise ValueError(f"No GGUF files found in repository {repo_id}")
        filename = gguf_files[0]
        logger.info("Selected file: %s", filename)

    logger.info("Downloading %s from %s...", filename, repo_id)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=local_dir,
    )
    logger.info("Downloaded to: %s", path)
    return path


def find_mmproj_file(repo_id: str) -> Optional[str]:
    """Find a multimodal projector file in a HuggingFace repository.

    Searches for files matching common mmproj naming patterns.

    Args:
        repo_id: HuggingFace repository ID.

    Returns:
        Filename of the mmproj file, or None if not found.
    """
    try:
        from huggingface_hub import list_repo_files
    except ImportError:
        raise ImportError(
            "huggingface_hub is required. "
            "Install it with: pip install huggingface_hub"
        )

    files = list_repo_files(repo_id)
    mmproj_patterns = ["mmproj", "vision", "projector", "clip"]
    for f in files:
        if f.endswith(".gguf"):
            name_lower = f.lower()
            if any(p in name_lower for p in mmproj_patterns):
                return f
    return None


def download_model_pair(
    repo_id: str,
    model_filename: Optional[str] = None,
    mmproj_filename: Optional[str] = None,
    local_dir: Optional[str] = None,
) -> Tuple[str, str]:
    """Download both the language model and multimodal projector.

    Args:
        repo_id: HuggingFace repository ID.
        model_filename: Language model filename. Auto-detected if None.
        mmproj_filename: Projector filename. Auto-detected if None.
        local_dir: Local directory for downloads.

    Returns:
        Tuple of (model_path, mmproj_path).

    Raises:
        ValueError: If required files cannot be found.
    """
    try:
        from huggingface_hub import list_repo_files
    except ImportError:
        raise ImportError(
            "huggingface_hub is required. "
            "Install it with: pip install huggingface_hub"
        )

    files = list_repo_files(repo_id)
    gguf_files = [f for f in files if f.endswith(".gguf")]

    if not gguf_files:
        raise ValueError(f"No GGUF files found in repository {repo_id}")

    # Identify mmproj file
    if mmproj_filename is None:
        mmproj_filename = find_mmproj_file(repo_id)
        if mmproj_filename is None:
            raise ValueError(
                f"Could not find mmproj file in {repo_id}. "
                "Specify it explicitly with --mmproj-filename."
            )

    # Identify model file (any GGUF that is not the mmproj)
    if model_filename is None:
        model_candidates = [f for f in gguf_files if f != mmproj_filename]
        if not model_candidates:
            raise ValueError(
                f"Could not find language model GGUF in {repo_id}. "
                "Specify it explicitly with --model-filename."
            )
        model_filename = model_candidates[0]

    model_path = download_model_from_hf(repo_id, model_filename, local_dir)
    mmproj_path = download_model_from_hf(repo_id, mmproj_filename, local_dir)

    return model_path, mmproj_path
