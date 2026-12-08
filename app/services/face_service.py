"""Face detection with YuNet and face embedding with AuraFace v1."""

import threading

import cv2
import numpy as np
import onnxruntime as ort

from app.core.config import settings
from app.core.exceptions import NoFaceDetectedError, MultipleFacesDetectedError
from app.utils.model_files import DETECTOR, RECOGNIZER, ensure_model

DET_SCORE_THRESHOLD = 0.8
DET_NMS_THRESHOLD = 0.3

_ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
_ALIGNED_SIZE = 112

_INPUT_MEAN = 127.5
_INPUT_STD = 127.5

_model_lock = threading.Lock()
_recognizer: ort.InferenceSession | None = None
_thread_local = threading.local()


def load_models() -> None:
    """Load both models, downloading them on first use.

    Called at startup, so the first request does not pay for it.
    """
    _get_recognizer()
    _get_detector()


def _get_recognizer() -> ort.InferenceSession:
    """Return the shared AuraFace session, loading it on first use.

    Loading is guarded by a lock so concurrent first calls load the model
    only once. An onnxruntime session can be shared between threads.

    Returns:
        The AuraFace inference session.
    """
    global _recognizer

    if _recognizer is not None:
        return _recognizer

    with _model_lock:
        if _recognizer is None:
            path = ensure_model(RECOGNIZER)
            _recognizer = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    return _recognizer


def _get_detector() -> cv2.FaceDetectorYN:
    """Return this thread's YuNet detector, creating it on first use.

    YuNet keeps its input size between calls, so each worker thread gets its
    own detector instead of sharing one. A detection counts as a face when its
    confidence is at least `DET_SCORE_THRESHOLD`; detections overlapping more
    than `DET_NMS_THRESHOLD` are merged into one.

    Returns:
        The YuNet face detector.
    """
    detector = getattr(_thread_local, "detector", None)

    if detector is None:
        with _model_lock:
            path = ensure_model(DETECTOR)
        detector = cv2.FaceDetectorYN.create(
            str(path), "", tuple(settings.DET_SIZE), DET_SCORE_THRESHOLD, DET_NMS_THRESHOLD
        )
        _thread_local.detector = detector

    return detector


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
    faces = _detect_faces(image)

    if len(faces) == 0:
        raise NoFaceDetectedError(source=source)

    if len(faces) > 1:
        raise MultipleFacesDetectedError(source=source, count=len(faces))

    landmarks = faces[0, 4:14].reshape(5, 2)
    aligned = _align_face(image, landmarks)
    embedding = _embed_aligned_face(aligned)
    return _l2_normalise(embedding)


def _detect_faces(image: np.ndarray) -> np.ndarray:
    """Find faces with YuNet.

    The image is scaled, keeping its aspect ratio, to fit inside `DET_SIZE`, as
    InsightFace did. Coordinates are scaled back to the original image.

    Args:
        image: BGR image array of shape (H, W, 3).

    Returns:
        One row per face: box x, y, width, height, then x, y of the five
        landmarks, then the confidence score.
    """
    height, width = image.shape[:2]
    det_width, det_height = settings.DET_SIZE
    scale = min(det_width / width, det_height / height)

    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    scaled = cv2.resize(image, (scaled_width, scaled_height))

    detector = _get_detector()
    detector.setInputSize((scaled_width, scaled_height))
    _, faces = detector.detect(scaled)

    if faces is None:
        return np.empty((0, 15), dtype=np.float32)

    faces = faces.copy()
    faces[:, :14] /= scale
    return faces


def _align_face(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Warp a face so its landmarks sit on the ArcFace template.

    The template holds ArcFace's reference positions of the five landmarks in a
    112 x 112 crop: eye, eye, nose tip, mouth corner, mouth corner, left to
    right in the image. YuNet returns its landmarks in this same order.

    Args:
        image: BGR image array of shape (H, W, 3).
        landmarks: The face's five landmarks as a (5, 2) array, in image pixels.

    Returns:
        Aligned 112 x 112 BGR face crop.
    """
    matrix = _similarity_transform(landmarks.astype(np.float64), _ARCFACE_TEMPLATE.astype(np.float64))
    return cv2.warpAffine(image, matrix, (_ALIGNED_SIZE, _ALIGNED_SIZE), borderValue=0.0)


def _similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Estimate the rotation, uniform scale and shift that best map src onto dst.

    Least-squares fit (Umeyama's method), the same estimate InsightFace's
    alignment gets from scikit-image.

    Args:
        src: Source points as an (N, 2) array.
        dst: Destination points as an (N, 2) array.

    Returns:
        2 x 3 affine matrix for `cv2.warpAffine`.
    """
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centred = src - src_mean
    dst_centred = dst - dst_mean

    covariance = dst_centred.T @ src_centred / len(src)
    u, singular_values, vt = np.linalg.svd(covariance)

    reflection_fix = np.ones(2)
    if np.linalg.det(covariance) < 0:
        reflection_fix[-1] = -1

    rotation = u @ np.diag(reflection_fix) @ vt
    scale = (singular_values * reflection_fix).sum() / src_centred.var(axis=0).sum()
    translation = dst_mean - scale * rotation @ src_mean

    return np.hstack([scale * rotation, translation[:, None]])


def _embed_aligned_face(aligned: np.ndarray) -> np.ndarray:
    """Run AuraFace on an aligned face crop.

    AuraFace takes RGB pixels scaled from [0, 255] to [-1, 1].

    Args:
        aligned: Aligned 112 x 112 BGR face crop.

    Returns:
        Raw 512-dimensional embedding.
    """
    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
    blob = ((rgb - _INPUT_MEAN) / _INPUT_STD).transpose(2, 0, 1)[np.newaxis]

    recognizer = _get_recognizer()
    input_name = recognizer.get_inputs()[0].name
    output = recognizer.run(None, {input_name: blob})[0]
    return output[0]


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