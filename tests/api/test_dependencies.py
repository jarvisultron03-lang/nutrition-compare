import pytest
from fastapi import FastAPI, HTTPException, Request, status

from nutrition_label_scanner.api.dependencies import (
    get_detector,
    get_extractor,
    get_ocr_engine,
    get_settings,
)
from nutrition_label_scanner.config.settings import Settings


def create_request(**state_values: object) -> Request:
    app = FastAPI()

    for name, value in state_values.items():
        setattr(app.state, name, value)

    return Request({"type": "http", "app": app})


def test_get_settings_returns_application_settings():
    settings = Settings(_env_file=None)
    request = create_request(settings=settings)

    assert get_settings(request) is settings


def test_get_detector_returns_initialized_detector():
    detector = object()
    request = create_request(detector=detector)

    assert get_detector(request) is detector


def test_get_detector_raises_503_when_unavailable():
    request = create_request(detector=None)

    with pytest.raises(HTTPException) as exc_info:
        get_detector(request)

    assert exc_info.value.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert exc_info.value.detail == "Detection service is not available."


def test_get_ocr_engine_returns_initialized_engine():
    ocr_engine = object()
    request = create_request(ocr_engine=ocr_engine)

    assert get_ocr_engine(request) is ocr_engine


def test_get_ocr_engine_raises_503_when_unavailable():
    request = create_request(ocr_engine=None)

    with pytest.raises(HTTPException) as exc_info:
        get_ocr_engine(request)

    assert exc_info.value.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert exc_info.value.detail == "OCR service is not available."


def test_get_extractor_returns_configured_extractor():
    extractor = object()
    request = create_request(extractor=extractor)

    assert get_extractor(request) is extractor


def test_get_extractor_returns_none_when_not_configured():
    request = create_request(extractor=None)

    assert get_extractor(request) is None
