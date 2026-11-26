"""Face detection and embedding with InsightFace."""

import threading

import numpy as np
from insightface.app import FaceAnalysis

from app.core.config import settings
from app.core.exceptions import NoFaceDetectedError, MultipleFacesDetectedError

_model_lock = threading.Lock()
_face_app: FaceAnalysis | None = None


def get_face_app() -> FaceAnalysis:
    """Return the shared InsightFace model, loading it on first use.

    Loading is guarded by a lock so concurrent first calls load the model
    only once.

    Returns:
        The prepared FaceAnalysis instance.
    """
    global _face_app

    if _face_app is not None:
        return _face_app

    with _model_lock:
        if _face_app is None:
            app = FaceAnalysis(
                name=settings.INSIGHTFACE_MODEL,
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=0, det_size=settings.DET_SIZE)
            _face_app = app

    return _face_app


def get_embedding(image: np.ndarray, source: str = "image") -> np.ndarray:
    """Detect exactly one face in an image and return its normalised embedding.

    Args:
        image: BGR image array of shape (H, W, 3).
        source: Label for the image used in error messages, e.g. "snapshot".

    Returns:
        L2-normalised face embedding.

    Raises:
        NoFaceDetectedError: If no face is found.
        MultipleFacesDetectedError: If more than one face is found.
    """
    face_app = get_face_app()
    faces = face_app.get(image)

    if len(faces) == 0:
        raise NoFaceDetectedError(source=source)

    if len(faces) > 1:
        raise MultipleFacesDetectedError(source=source, count=len(faces))

    embedding = faces[0].embedding
    return _l2_normalise(embedding)


def _l2_normalise(vector: np.ndarray) -> np.ndarray:
    """Scale a vector to unit length so cosine similarity becomes a dot product.

    Args:
        vector: Raw embedding vector.

    Returns:
        Unit-length float32 vector, or the input unchanged if its norm is zero.
    """
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return vector
    return (vector / norm).astype(np.float32)