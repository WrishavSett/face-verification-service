"""Validation and decoding of uploaded and stored images."""

import numpy as np
import cv2
from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import InvalidImageError, ReferenceImageError

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024


async def decode_upload_to_bgr(upload: UploadFile) -> np.ndarray:
    """Validate an uploaded image and decode it to a BGR array.

    Args:
        upload: Image file from a multipart form field.

    Returns:
        BGR image array of shape (H, W, 3).

    Raises:
        InvalidImageError: If the file type is not allowed, the file is too
            large, or the bytes cannot be decoded as an image.
    """
    _validate_content_type(upload.content_type)

    contents = await upload.read()

    _validate_file_size(contents)

    return await run_in_threadpool(_decode_bytes_to_bgr, contents)


def decode_file_to_bgr(path) -> np.ndarray:
    """Read a stored reference photo from disk as a BGR array.

    Args:
        path: Path to a JPEG or PNG file.

    Returns:
        BGR image array of shape (H, W, 3).

    Raises:
        ReferenceImageError: If the file cannot be decoded as an image.
    """
    img = cv2.imread(str(path))

    if img is None:
        raise ReferenceImageError("Could not decode reference image")

    return img


def _validate_content_type(content_type: str | None) -> None:
    """Check that the upload's MIME type is allowed.

    Args:
        content_type: MIME type of the upload.

    Raises:
        InvalidImageError: If the MIME type is not JPEG or PNG.
    """
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise InvalidImageError(
            f"Unsupported file type '{content_type}'. "
            f"Accepted types: {', '.join(ALLOWED_CONTENT_TYPES)}"
        )


def _validate_file_size(contents: bytes) -> None:
    """Check that the upload is within the size limit.

    Args:
        contents: Raw bytes of the upload.

    Raises:
        InvalidImageError: If the upload is larger than `MAX_FILE_SIZE_BYTES`.
    """
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise InvalidImageError(
            f"File size {len(contents) / (1024 * 1024):.1f} MB "
            f"exceeds the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit"
        )


def _decode_bytes_to_bgr(contents: bytes) -> np.ndarray:
    """Decode raw image bytes to a BGR array.

    Args:
        contents: Raw image bytes.

    Returns:
        BGR image array of shape (H, W, 3).

    Raises:
        InvalidImageError: If the bytes cannot be decoded as an image.
    """
    nparr = np.frombuffer(contents, dtype=np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise InvalidImageError("Uploaded bytes could not be decoded as an image")

    return img