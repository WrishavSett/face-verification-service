"""Local file storage for students' reference photos."""

from pathlib import Path

import numpy as np

from app.core.config import settings
from app.core.exceptions import StudentNotFoundError
from app.utils.image_utils import decode_file_to_bgr

SUPPORTED_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def get_reference_image(student_id: str) -> np.ndarray:
    """Load a student's reference photo as a BGR image array.

    Args:
        student_id: University identification number of the student.

    Returns:
        BGR image array of the reference photo.

    Raises:
        StudentNotFoundError: If no reference photo exists for the student.
        ReferenceImageError: If the stored photo cannot be decoded.
    """
    photo_path = _resolve_photo_path(student_id)
    return decode_file_to_bgr(photo_path)


def save_reference_image(student_id: str, contents: bytes, extension: str):
    """Save a student's reference photo, replacing any existing one.

    Args:
        student_id: University identification number of the student.
        contents: Raw image bytes.
        extension: File extension including the leading dot, e.g. ".jpg".
    """
    _ensure_photo_dir()
    _remove_existing(student_id)

    dest = settings.PHOTO_DIR / f"{student_id}{extension}"
    dest.write_bytes(contents)


def _resolve_photo_path(student_id: str) -> Path:
    """Find a student's reference photo under any supported extension.

    Args:
        student_id: University identification number of the student.

    Returns:
        Path to the reference photo.

    Raises:
        StudentNotFoundError: If no reference photo exists for the student.
    """
    for ext in SUPPORTED_EXTENSIONS:
        candidate = settings.PHOTO_DIR / f"{student_id}{ext}"
        if candidate.exists():
            return candidate

    raise StudentNotFoundError(student_id)


def _ensure_photo_dir() -> None:
    """Create the photo directory and any missing parents."""
    settings.PHOTO_DIR.mkdir(parents=True, exist_ok=True)


def _remove_existing(student_id: str) -> None:
    """Delete a student's reference photo under every supported extension.

    Args:
        student_id: University identification number of the student.
    """
    for ext in SUPPORTED_EXTENSIONS:
        candidate = settings.PHOTO_DIR / f"{student_id}{ext}"
        if candidate.exists():
            candidate.unlink()