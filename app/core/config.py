"""Application settings loaded from the `.config` file."""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    """Service settings, read from `.config` or environment variables.

    Attributes:
        DET_SIZE: Size (width, height) that images are scaled to fit inside,
            keeping their aspect ratio, before face detection.
        SIMILARITY_THRESHOLD: Minimum cosine similarity for a positive verification.
        PHOTO_DIR: Directory where enrolled reference photos are stored.
        API_V1_PREFIX: Route prefix for version 1 of the API.
        PROJECT_NAME: Human-readable service name, shown in the API docs and logs.
    """

    DET_SIZE: tuple[int, int] = (320, 320)
    SIMILARITY_THRESHOLD: float = 0.60
    PHOTO_DIR: Path = Path("storage/student_photos")
    API_V1_PREFIX: str = "/api/v1"
    PROJECT_NAME: str = "Face Verification Service"

    class Config:
        """Read settings from the `.config` file as UTF-8."""

        env_file = ".config"
        env_file_encoding = "utf-8"


settings = Settings()