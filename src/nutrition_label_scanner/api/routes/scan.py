import json
import logging
from pathlib import Path
from typing import Annotated, Any, BinaryIO
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from nutrition_label_scanner.api.dependencies import (
    get_detector,
    get_extractor,
    get_ocr_engine,
    get_settings,
)
from nutrition_label_scanner.api.models.scan import (
    DetectionResponse,
    ScanResponse,
)
from nutrition_label_scanner.config.settings import Settings
from nutrition_label_scanner.pipeline import (
    ImageReadError,
    NutritionLabelPipeline,
    PipelineError,
)

router = APIRouter(prefix="/api/v1", tags=["scan"])
logger = logging.getLogger(__name__)

CHUNK_SIZE = 64 * 1024


class UploadTooLargeError(Exception):
    """Raised when an uploaded file exceeds the configured size limit."""


def _save_upload(
    source: BinaryIO,
    destination: Path,
    max_bytes: int,
) -> None:
    """Copy an upload to disk while enforcing its maximum size."""

    total_bytes = 0
    destination_created = False

    try:
        with destination.open("xb") as output:
            destination_created = True

            while chunk := source.read(CHUNK_SIZE):
                total_bytes += len(chunk)

                if total_bytes > max_bytes:
                    raise UploadTooLargeError

                output.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file is empty.",
            )

    except Exception:
        if destination_created:
            destination.unlink(missing_ok=True)
        raise


@router.post("/scan", response_model=ScanResponse)
async def scan_nutrition_label(
    request: Request,
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_settings)],
    detector: Annotated[Any, Depends(get_detector)],
    ocr_engine: Annotated[Any, Depends(get_ocr_engine)],
    extractor: Annotated[Any | None, Depends(get_extractor)],
) -> ScanResponse:
    """Detect and OCR a nutrition label from an uploaded image."""

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename is required.",
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in settings.allowed_image_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported image file extension.",
        )

    request_id = str(uuid4())
    workspace = settings.artifacts_dir / request_id

    input_path = workspace / f"{request_id}{extension}"

    try:
        workspace.mkdir(parents=True, exist_ok=False)

        await run_in_threadpool(
            _save_upload,
            file.file,
            input_path,
            settings.upload_max_bytes,
        )
    except UploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Uploaded image exceeds the maximum allowed size.",
        ) from exc
    finally:
        await file.close()

    pipeline = NutritionLabelPipeline(
        detector,
        ocr_engine,
        extractor=extractor,
        output_dir=workspace,
    )

    try:
        async with request.app.state.inference_semaphore:
            result = await run_in_threadpool(pipeline.process, input_path)

    except ImageReadError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is not a readable image.",
        ) from exc
    except PipelineError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Nutrition-label processing failed.",
        ) from exc
    except Exception as exc:
        # Provider exceptions are deliberately hidden from the public response.
        logger.exception("Nutrition extraction or scan processing failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Nutrition extraction failed. Check API configuration and retry.",
        ) from exc

    ocr_input = None
    extraction = (
        result.extraction_response.result if result.extraction_response else None
    )
    detections = []

    if result.ocr_input_path is not None:
        try:
            ocr_input = json.loads(result.ocr_input_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Could not read nutrition-label OCR results.",
            ) from exc

    for detection in result.detections:
        points = detection.quadrilateral

        detections.append(
            DetectionResponse(
                confidence=detection.confidence,
                class_id=detection.class_id,
                class_name=detection.class_name,
                quadrilateral=(
                    (float(points[0, 0]), float(points[0, 1])),
                    (float(points[1, 0]), float(points[1, 1])),
                    (float(points[2, 0]), float(points[2, 1])),
                    (float(points[3, 0]), float(points[3, 1])),
                ),
            )
        )

    return ScanResponse(
        request_id=request_id,
        status=result.status,
        image_id=result.image_id,
        detections=detections,
        ocr_input=ocr_input,
        extraction=extraction,
        extraction_provider=(
            result.extraction_response.provider if result.extraction_response else None
        ),
        extraction_model=(
            result.extraction_response.model if result.extraction_response else None
        ),
    )
