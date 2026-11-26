"""Response schemas returned by the API."""

from pydantic import BaseModel, Field


class VerifyResponse(BaseModel):
    """Result of a verification request.

    Attributes:
        verified: True if the similarity score meets the threshold.
        score: Cosine similarity between the two face embeddings, from 0.0 to 1.0.
        student_id: The student_id from the request.
    """

    verified: bool
    score: float = Field(..., ge=0.0, le=1.0)
    student_id: str


class EnrollResponse(BaseModel):
    """Result of an enrollment request.

    Attributes:
        enrolled: True if the reference photo was stored.
        student_id: The student_id from the request.
        message: Human-readable confirmation.
    """

    enrolled: bool
    student_id: str
    message: str


class ErrorResponse(BaseModel):
    """Body of every error response.

    Attributes:
        error: Machine-readable error code.
        detail: Human-readable explanation of the error.
    """

    error: str
    detail: str