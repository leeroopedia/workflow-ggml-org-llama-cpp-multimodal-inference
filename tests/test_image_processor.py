"""Tests for image preprocessing."""

import tempfile

import pytest
from PIL import Image

from src.media.image_processor import ImageProcessor, SUPPORTED_FORMATS


class TestImageProcessor:
    """Tests for ImageProcessor."""

    def test_supported_formats(self):
        """Common image formats should be supported."""
        assert ".jpg" in SUPPORTED_FORMATS
        assert ".jpeg" in SUPPORTED_FORMATS
        assert ".png" in SUPPORTED_FORMATS
        assert ".bmp" in SUPPORTED_FORMATS

    def test_load_from_file(self):
        """Should load a valid image file."""
        processor = ImageProcessor()
        # Create a test image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            img = Image.new("RGB", (100, 100), color="red")
            img.save(f.name)
            loaded = processor.load_from_file(f.name)

        assert loaded.width == 100
        assert loaded.height == 100
        assert loaded.mode == "RGB"

    def test_load_missing_file(self):
        """Should raise FileNotFoundError for missing files."""
        processor = ImageProcessor()
        with pytest.raises(FileNotFoundError):
            processor.load_from_file("/nonexistent/image.png")

    def test_unsupported_format(self):
        """Should raise ValueError for unsupported formats."""
        processor = ImageProcessor()
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"not an image")
            f.flush()
            with pytest.raises(ValueError, match="Unsupported image format"):
                processor.load_from_file(f.name)

    def test_resize(self):
        """Should resize images that exceed max_size."""
        processor = ImageProcessor(max_size=50)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            img = Image.new("RGB", (200, 100), color="blue")
            img.save(f.name)
            loaded = processor.load_from_file(f.name)

        assert loaded.width <= 50
        assert loaded.height <= 50
        # Aspect ratio should be preserved
        assert abs(loaded.width / loaded.height - 2.0) < 0.1

    def test_no_resize_when_small(self):
        """Should not resize images within max_size."""
        processor = ImageProcessor(max_size=200)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            img = Image.new("RGB", (100, 100), color="green")
            img.save(f.name)
            loaded = processor.load_from_file(f.name)

        assert loaded.width == 100
        assert loaded.height == 100

    def test_rgba_to_rgb_conversion(self):
        """Should convert RGBA images to RGB."""
        processor = ImageProcessor(force_rgb=True)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
            img.save(f.name)
            loaded = processor.load_from_file(f.name)

        assert loaded.mode == "RGB"

    def test_to_data_uri(self):
        """Should produce a valid base64 data URI."""
        img = Image.new("RGB", (10, 10), color="red")
        uri = ImageProcessor.to_data_uri(img, fmt="png")
        assert uri.startswith("data:image/png;base64,")
        assert len(uri) > 30

    def test_load_from_bytes(self):
        """Should load an image from bytes."""
        import io

        processor = ImageProcessor()
        img = Image.new("RGB", (50, 50), color="blue")
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        loaded = processor.load_from_bytes(buffer.getvalue())
        assert loaded.width == 50
        assert loaded.height == 50
