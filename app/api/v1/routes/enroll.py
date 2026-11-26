"""Enrollment endpoint for storing a student's reference photo."""

from fastapi import APIRouter, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.logger import get_logger
from app.models.responses import EnrollResponse
from app.services import face_service, storage_service
from app.utils.image_utils import decode_upload_to_bgr

logger = get_logger(__name__)

router = APIRouter()

_CONTENT_TYPE_TO_EXTENSION = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
}


@router.post("/enroll", response_model=EnrollResponse)
async def enroll(
    student_id: str = Form(...),
    image: UploadFile = File(...),
) -> EnrollResponse:
    """Store a student's reference photo after checking it shows exactly one face.

    Any existing reference photo for the student is replaced.

    Args:
        student_id: University identification number of the student.
        image: Passport photo of the student, as JPEG or PNG.

    Returns:
        Confirmation that the photo was enrolled.

    Raises:
        InvalidImageError: If the upload is not a supported, decodable image.
        NoFaceDetectedError: If no face is found in the photo.
        MultipleFacesDetectedError: If more than one face is found in the photo.
    """
    image_bgr = await decode_upload_to_bgr(image)

    await run_in_threadpool(face_service.get_embedding, image_bgr, source="enrollment image")

    extension = _resolve_extension(image.content_type)

    await image.seek(0)
    contents = await image.read()

    await run_in_threadpool(storage_service.save_reference_image, student_id, contents, extension)

    logger.info("Enrolled reference photo for student '%s'", student_id)

    return EnrollResponse(
        enrolled=True,
        student_id=student_id,
        message=f"Reference photo enrolled successfully for student {student_id}",
    )


def _resolve_extension(content_type: str | None) -> str:
    """Map an image MIME type to a file extension, defaulting to ".jpg".

    Args:
        content_type: MIME type of the upload.

    Returns:
        File extension including the leading dot.
    """
    return _CONTENT_TYPE_TO_EXTENSION.get(content_type or "", ".jpg")
