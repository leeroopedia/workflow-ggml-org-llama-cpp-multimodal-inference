"""
Audio preprocessing for multimodal inference.

Handles loading, resampling, and format conversion of audio files
for models that support audio input (e.g., Qwen2-Audio, Ultravox).
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Supported audio formats
SUPPORTED_AUDIO_FORMATS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# Default sample rate expected by most audio-capable models
DEFAULT_SAMPLE_RATE = 16000


class AudioProcessor:
    """Preprocesses audio files for multimodal inference.

    Loads audio from files, resamples to the expected sample rate,
    converts to mono, and normalizes amplitude. Designed for models
    that accept audio input alongside text.

    Example:
        >>> processor = AudioProcessor(target_sr=16000)
        >>> samples, sr = processor.load_from_file("speech.wav")
        >>> print(f"Loaded {len(samples)} samples at {sr} Hz")
    """

    def __init__(
        self,
        target_sr: int = DEFAULT_SAMPLE_RATE,
        mono: bool = True,
        normalize: bool = True,
        max_duration: Optional[float] = None,
    ):
        """Initialize the audio processor.

        Args:
            target_sr: Target sample rate in Hz. Most models expect 16000.
            mono: Convert stereo audio to mono.
            normalize: Normalize audio to [-1, 1] range.
            max_duration: Maximum audio duration in seconds. None for no limit.
        """
        self.target_sr = target_sr
        self.mono = mono
        self.normalize = normalize
        self.max_duration = max_duration

    def load_from_file(self, path: str) -> Tuple[np.ndarray, int]:
        """Load and preprocess audio from a file.

        Args:
            path: Path to the audio file.

        Returns:
            Tuple of (samples as float32 numpy array, sample rate).

        Raises:
            FileNotFoundError: If the audio file does not exist.
            ValueError: If the format is not supported.
            ImportError: If required audio libraries are not installed.
        """
        audio_path = Path(path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        suffix = audio_path.suffix.lower()
        if suffix not in SUPPORTED_AUDIO_FORMATS:
            raise ValueError(
                f"Unsupported audio format: {suffix}. "
                f"Supported: {', '.join(sorted(SUPPORTED_AUDIO_FORMATS))}"
            )

        logger.info("Loading audio: %s", path)

        try:
            import soundfile as sf

            samples, sr = sf.read(path, dtype="float32")
        except ImportError:
            try:
                import librosa

                samples, sr = librosa.load(
                    path, sr=None, mono=False, dtype=np.float32
                )
                # librosa returns (samples,) for mono, (channels, samples) for stereo
                if samples.ndim == 2:
                    samples = samples.T  # Transpose to (samples, channels)
            except ImportError:
                raise ImportError(
                    "Audio processing requires either 'soundfile' or 'librosa'. "
                    "Install with: pip install soundfile  OR  pip install librosa"
                )

        logger.info(
            "Loaded audio: %.2f seconds, %d Hz, %s",
            len(samples) / sr,
            sr,
            "stereo" if samples.ndim > 1 and samples.shape[1] > 1 else "mono",
        )

        # Convert to mono if needed
        if self.mono and samples.ndim > 1 and samples.shape[1] > 1:
            logger.debug("Converting to mono")
            samples = np.mean(samples, axis=1)

        # Ensure 1D array
        if samples.ndim > 1 and samples.shape[1] == 1:
            samples = samples.flatten()

        # Resample if needed
        if sr != self.target_sr:
            samples = self._resample(samples, sr, self.target_sr)
            sr = self.target_sr

        # Truncate if max_duration is set
        if self.max_duration is not None:
            max_samples = int(self.max_duration * sr)
            if len(samples) > max_samples:
                logger.debug(
                    "Truncating audio from %.2f to %.2f seconds",
                    len(samples) / sr,
                    self.max_duration,
                )
                samples = samples[:max_samples]

        # Normalize amplitude
        if self.normalize:
            max_val = np.max(np.abs(samples))
            if max_val > 0:
                samples = samples / max_val

        samples = samples.astype(np.float32)
        logger.info(
            "Preprocessed audio: %d samples at %d Hz (%.2f sec)",
            len(samples),
            sr,
            len(samples) / sr,
        )
        return samples, sr

    @staticmethod
    def _resample(
        samples: np.ndarray, orig_sr: int, target_sr: int
    ) -> np.ndarray:
        """Resample audio to a different sample rate.

        Uses linear interpolation for simplicity. For higher quality,
        install librosa which provides proper resampling.

        Args:
            samples: Input audio samples.
            orig_sr: Original sample rate.
            target_sr: Target sample rate.

        Returns:
            Resampled audio samples.
        """
        try:
            import librosa

            logger.debug("Resampling %d -> %d Hz (librosa)", orig_sr, target_sr)
            return librosa.resample(
                samples, orig_sr=orig_sr, target_sr=target_sr
            )
        except ImportError:
            # Fallback to linear interpolation
            logger.debug(
                "Resampling %d -> %d Hz (linear interpolation)",
                orig_sr,
                target_sr,
            )
            duration = len(samples) / orig_sr
            new_length = int(duration * target_sr)
            indices = np.linspace(0, len(samples) - 1, new_length)
            return np.interp(indices, np.arange(len(samples)), samples).astype(
                np.float32
            )

    @staticmethod
    def get_audio_info(path: str) -> dict:
        """Get metadata about an audio file without fully loading it.

        Args:
            path: Path to the audio file.

        Returns:
            Dictionary with keys: duration, sample_rate, channels, format.
        """
        try:
            import soundfile as sf

            info = sf.info(path)
            return {
                "duration": info.duration,
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "format": info.format,
            }
        except ImportError:
            return {"path": path, "note": "Install soundfile for metadata"}
