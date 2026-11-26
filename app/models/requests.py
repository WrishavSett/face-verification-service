"""Request schemas for the API's form fields."""

from pydantic import BaseModel, Field, field_validator


class VerifyRequest(BaseModel):
    """Request schema for the verify endpoint.

    Attributes:
        student_id: University identification number of the student.
    """

    student_id: str = Field(..., min_length=1, max_length=64)

    @field_validator("student_id")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        """Strip surrounding whitespace and reject a blank student_id.

        Args:
            v: Raw student_id value.

        Returns:
            The stripped student_id.

        Raises:
            ValueError: If student_id is empty after stripping.
        """
        stripped = v.strip()
        if not stripped:
            raise ValueError("student_id must not be blank")
        return stripped


class EnrollRequest(BaseModel):
    """Request schema for the enroll endpoint.

    Attributes:
        student_id: University identification number of the student.
    """

    student_id: str = Field( ..., min_length=1, max_length=64)

    @field_validator("student_id")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        """Strip surrounding whitespace and reject a blank student_id.

        Args:
            v: Raw student_id value.

        Returns:
            The stripped student_id.

        Raises:
            ValueError: If student_id is empty after stripping.
        """
        stripped = v.strip()
        if not stripped:
            raise ValueError("student_id must not be blank")
        return stripped