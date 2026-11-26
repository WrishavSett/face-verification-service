"""Application errors and the HTTP status and error code each one maps to."""


class AppError(Exception):
    """Base class for errors returned to the client as a JSON error response.

    Attributes:
        status_code: HTTP status code of the response.
        error_code: Machine-readable error code placed in the response body.
    """

    status_code: int
    error_code: str


class InvalidImageError(AppError):
    """Raised when an uploaded file is not a supported, decodable image.

    Args:
        detail: Human-readable explanation of the problem.
    """

    status_code = 400
    error_code = "INVALID_IMAGE"

    def __init__(self, detail: str = "Could not decode image"):
        super().__init__(detail)


class StudentNotFoundError(AppError):
    """Raised when no reference photo exists for a student.

    Args:
        student_id: University identification number that was looked up.
    """

    status_code = 404
    error_code = "STUDENT_NOT_FOUND"

    def __init__(self, student_id: str):
        super().__init__(f"No reference photo found for student: {student_id}")


class NoFaceDetectedError(AppError):
    """Raised when no face is detected in an image.

    Args:
        source: Label of the image that failed, e.g. "snapshot".
    """

    status_code = 422
    error_code = "NO_FACE_DETECTED"

    def __init__(self, source: str = "image"):
        super().__init__(f"No face detected in {source}")


class MultipleFacesDetectedError(AppError):
    """Raised when more than one face is detected in an image.

    Args:
        source: Label of the image that failed, e.g. "snapshot".
        count: Number of faces detected.
    """

    status_code = 422
    error_code = "MULTIPLE_FACES_DETECTED"

    def __init__(self, source: str = "image", count: int = 0):
        super().__init__(f"Expected 1 face in {source}, found {count}")


class ReferenceImageError(AppError):
    """Raised when a stored reference photo cannot be used for verification."""

    status_code = 422
    error_code = "INVALID_REFERENCE_IMAGE"


class NoFaceInReferenceError(ReferenceImageError):
    """Raised when no face is detected in a stored reference photo."""

    error_code = "NO_FACE_IN_REFERENCE"


class MultipleFacesInReferenceError(ReferenceImageError):
    """Raised when more than one face is detected in a stored reference photo."""

    error_code = "MULTIPLE_FACES_IN_REFERENCE"
