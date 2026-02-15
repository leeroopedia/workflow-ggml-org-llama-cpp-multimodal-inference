"""
Image preprocessing for multimodal inference.

Handles loading, validation, resizing, and format conversion of images
before they are encoded by the CLIP vision projector.
"""

import base64
import io
import logging
from pathlib import Path
from typing import Optional, Tuple, Union

from PIL import Image

logger = logging.getLogger(__name__)

# Supported image formats (via Pillow / stb_image in llama.cpp)
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff"}


class ImageProcessor:
    """Preprocesses images for multimodal inference.

    Loads images from files, URLs, or raw bytes and prepares them for
    encoding by the vision projector. Handles format validation, optional
    resizing, and conversion to the expected format.

    Example:
        >>> processor = ImageProcessor(max_size=1024)
        >>> image_data = processor.load_from_file("photo.jpg")
        >>> uri = processor.to_data_uri(image_data)
    """

    def __init__(
        self,
        max_size: Optional[int] = None,
        force_rgb: bool = True,
    ):
        """Initialize the image processor.

        Args:
            max_size: Maximum dimension (width or height) for resizing.
                None means no resizing. Images larger than this will be
                scaled down while preserving aspect ratio.
            force_rgb: Convert all images to RGB mode (strip alpha channel).
        """
        self.max_size = max_size
        self.force_rgb = force_rgb

    def load_from_file(self, path: str) -> Image.Image:
        """Load an image from a file path.

        Args:
            path: Path to the image file.

        Returns:
            A PIL Image object.

        Raises:
            FileNotFoundError: If the image file does not exist.
            ValueError: If the file format is not supported.
        """
        image_path = Path(path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")

        suffix = image_path.suffix.lower()
        if suffix not in SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported image format: {suffix}. "
                f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
            )

        logger.info("Loading image: %s", path)
        img = Image.open(path)

        if self.force_rgb and img.mode != "RGB":
            logger.debug("Converting image from %s to RGB", img.mode)
            img = img.convert("RGB")

        if self.max_size is not None:
            img = self._resize_if_needed(img)

        logger.info("Image loaded: %dx%d (%s)", img.width, img.height, img.mode)
        return img

    def load_from_bytes(self, data: bytes) -> Image.Image:
        """Load an image from raw bytes.

        Args:
            data: Raw image bytes (any supported format).

        Returns:
            A PIL Image object.
        """
        img = Image.open(io.BytesIO(data))

        if self.force_rgb and img.mode != "RGB":
            img = img.convert("RGB")

        if self.max_size is not None:
            img = self._resize_if_needed(img)

        return img

    def _resize_if_needed(self, img: Image.Image) -> Image.Image:
        """Resize the image if it exceeds the maximum dimension.

        Args:
            img: Input PIL Image.

        Returns:
            Resized image (or original if within limits).
        """
        if self.max_size is None:
            return img

        max_dim = max(img.width, img.height)
        if max_dim <= self.max_size:
            return img

        scale = self.max_size / max_dim
        new_width = int(img.width * scale)
        new_height = int(img.height * scale)

        logger.debug(
            "Resizing image from %dx%d to %dx%d",
            img.width, img.height, new_width, new_height,
        )
        return img.resize((new_width, new_height), Image.LANCZOS)

    @staticmethod
    def to_data_uri(img: Image.Image, fmt: str = "png") -> str:
        """Convert a PIL Image to a base64 data URI.

        This format is required by llama-cpp-python's chat handlers for
        passing images in chat completion messages.

        Args:
            img: PIL Image to encode.
            fmt: Output format ('png' or 'jpeg').

        Returns:
            A data URI string like 'data:image/png;base64,...'.
        """
        buffer = io.BytesIO()
        img.save(buffer, format=fmt.upper())
        b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
        mime_type = f"image/{fmt}"
        return f"data:{mime_type};base64,{b64}"

    @staticmethod
    def get_image_info(path: str) -> dict:
        """Get metadata about an image file without fully loading it.

        Args:
            path: Path to the image file.

        Returns:
            Dictionary with keys: width, height, format, mode.
        """
        img = Image.open(path)
        return {
            "width": img.width,
            "height": img.height,
            "format": img.format,
            "mode": img.mode,
        }
