import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nutrition_label_scanner.api.routes.health import router


@pytest.fixture
def app():
    application = FastAPI()
    application.include_router(router)
    return application


def test_liveness_returns_ok(app):
    with TestClient(app) as client:
        response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(
    ("detector", "ocr_engine"),
    [
        (None, None),
        (object(), None),
        (None, object()),
    ],
)
def test_readiness_returns_503_when_resources_are_missing(app, detector, ocr_engine):
    app.state.detector = detector
    app.state.ocr_engine = ocr_engine

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}


def test_readiness_returns_ready_when_resources_are_initialized(app):
    app.state.detector = object()
    app.state.ocr_engine = object()

    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}
