from typing import Any

from fastapi import HTTPException, Request, status

from nutrition_label_scanner.config.settings import Settings


def get_settings(request: Request) -> Settings:
    """Return application settings."""
    return request.app.state.settings


def get_detector(request: Request) -> Any:
    """Return the initialized YOLO detector."""
    detector = getattr(request.app.state, "detector", None)

    if detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Detection service is not available.",
        )

    return detector


def get_ocr_engine(request: Request) -> Any:
    """Return the initialized PaddleOCR engine."""
    ocr_engine = getattr(request.app.state, "ocr_engine", None)

    if ocr_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OCR service is not available.",
        )

    return ocr_engine


def get_extractor(request: Request) -> Any | None:
    """Return the configured extractor, if available."""
    return getattr(request.app.state, "extractor", None)
