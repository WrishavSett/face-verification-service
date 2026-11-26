"""Verification endpoint comparing a snapshot with a student's reference photo."""

from fastapi import APIRouter, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.exceptions import (
    MultipleFacesDetectedError,
    MultipleFacesInReferenceError,
    NoFaceDetectedError,
    NoFaceInReferenceError,
)
from app.core.logger import get_logger
from app.models.responses import VerifyResponse
from app.services import face_service, similarity_service, storage_service
from app.utils.image_utils import decode_upload_to_bgr

logger = get_logger(__name__)

router = APIRouter()


@router.post("/verify", response_model=VerifyResponse)
async def verify(
    student_id: str = Form(...),
    image: UploadFile = File(...),
) -> VerifyResponse:
    """Verify a student by comparing a webcam snapshot with their reference photo.

    Args:
        student_id: University identification number of the student.
        image: Webcam snapshot of the student's face, as JPEG or PNG.

    Returns:
        The verification decision and similarity score.

    Raises:
        InvalidImageError: If the snapshot is not a supported, decodable image.
        StudentNotFoundError: If no reference photo exists for the student.
        ReferenceImageError: If the stored reference photo cannot be decoded.
        NoFaceDetectedError: If no face is found in the snapshot.
        MultipleFacesDetectedError: If more than one face is found in the snapshot.
        NoFaceInReferenceError: If no face is found in the reference photo.
        MultipleFacesInReferenceError: If more than one face is found in the
            reference photo.
    """
    snapshot_bgr = await decode_upload_to_bgr(image)

    reference_bgr = await run_in_threadpool(storage_service.get_reference_image, student_id)

    snapshot_embedding = await run_in_threadpool(face_service.get_embedding, snapshot_bgr, source="snapshot")

    try:
        reference_embedding = await run_in_threadpool(face_service.get_embedding, reference_bgr, source="reference image")
    except NoFaceDetectedError as e:
        raise NoFaceInReferenceError(str(e)) from e
    except MultipleFacesDetectedError as e:
        raise MultipleFacesInReferenceError(str(e)) from e

    verified, score = similarity_service.evaluate(snapshot_embedding, reference_embedding)

    logger.info("Verification for student '%s': verified=%s score=%.4f", student_id, verified, score)

    return VerifyResponse(verified=verified, score=score, student_id=student_id)
