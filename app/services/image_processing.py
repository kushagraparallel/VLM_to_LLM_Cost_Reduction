"""Image decoding helpers shared by vision services."""

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_PIXELS = 40_000_000

# Keep the payload sent to vision-model APIs well under provider upload limits
# and quick to transfer. A lossless, full-resolution PNG of a ~20MP photo runs
# ~20MB (~27MB once base64-encoded), which is slow to upload and prone to
# connection resets on anything but a fast, stable link. Providers downscale
# oversized images server-side anyway (Groq resizes to this same 4000px
# limit), so resizing before upload loses no accuracy they would keep.
VLM_UPLOAD_MAX_SIDE = 4000
VLM_UPLOAD_JPEG_QUALITY = 85


class InvalidImageError(ValueError):
    """Raised when an uploaded payload is not a supported image."""


def decode_image(payload: bytes) -> tuple[Image.Image, np.ndarray]:
    """Decode image bytes into a normalized RGB image with a pixel-count limit."""
    if not payload:
        raise InvalidImageError("The uploaded file is empty.")

    try:
        with Image.open(BytesIO(payload)) as source:
            width, height = source.size
            if width * height > MAX_IMAGE_PIXELS:
                raise InvalidImageError(
                    f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel limit."
                )
            source.verify()
        with Image.open(BytesIO(payload)) as source:
            image = source.convert("RGB")
            image.load()
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise InvalidImageError("The upload is not a valid or supported image.") from exc

    return image, np.asarray(image)


def encode_for_vlm_upload(
    image: Image.Image,
    max_side: int = VLM_UPLOAD_MAX_SIDE,
    quality: int = VLM_UPLOAD_JPEG_QUALITY,
) -> tuple[bytes, str]:
    """Encode an image as a compact JPEG for sending to a vision-model API.

    Resizes to max_side on the long edge first, since this is what gets
    base64-encoded and uploaded to the VLM, not what OCR/detection run on.
    """
    width, height = image.size
    longest_side = max(width, height)
    if longest_side > max_side:
        scale = max_side / longest_side
        image = image.resize((round(width * scale), round(height * scale)), Image.LANCZOS)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue(), "image/jpeg"
