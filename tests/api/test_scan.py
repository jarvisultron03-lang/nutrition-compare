import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from nutrition_label_scanner.api.app import create_app
from nutrition_label_scanner.config.settings import Settings


def test_scan_returns_no_detection_for_valid_upload(tmp_path, monkeypatch):
    detector = SimpleNamespace(predict=Mock(return_value=[]))
    ocr_engine = Mock()

    settings = Settings(
        _env_file=None,
        artifacts_dir=tmp_path,
    )

    app = create_app(
        settings,
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    monkeypatch.setattr(
        cv2,
        "imread",
        Mock(return_value=np.zeros((100, 100, 3), dtype=np.uint8)),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "no_detection"
    assert data["image_id"] == data["request_id"]
    assert data["detections"] == []
    assert data["ocr_input"] is None

    detector.predict.assert_called_once()
    ocr_engine.predict.assert_not_called()


def test_scan_returns_detection_and_ocr_result(
    tmp_path,
    monkeypatch,
):
    from nutrition_label_scanner.detection.engine import Detection

    quadrilateral = np.array(
        [
            [10, 10],
            [110, 10],
            [110, 60],
            [10, 60],
        ],
        dtype=np.float32,
    )

    detection = Detection(
        confidence=0.98,
        class_id=0,
        class_name="nutrition_label",
        quadrilateral=quadrilateral,
    )

    detector = SimpleNamespace(
        predict=Mock(return_value=[detection]),
    )

    ocr_result = SimpleNamespace(
        result={
            "rec_texts": ["Energy 900 kcal"],
            "rec_scores": np.array([0.98]),
            "rec_boxes": np.array([[10, 10, 90, 30]]),
            "rec_polys": np.array([[[10, 10], [90, 10], [90, 30], [10, 30]]]),
        },
        document_orientation_angle=90,
    )

    ocr_engine = SimpleNamespace(
        predict=Mock(return_value=ocr_result),
        detection_model="PP-OCRv6_medium_det",
        recognition_model="PP-OCRv6_medium_rec",
        engine_version="3.7.0",
        model_settings={
            "use_doc_orientation_classify": True,
            "use_doc_unwarping": False,
            "use_textline_orientation": True,
        },
    )

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    monkeypatch.setattr(
        cv2,
        "imread",
        Mock(return_value=np.zeros((200, 200, 3), dtype=np.uint8)),
    )

    def fake_imwrite(path, image):
        with open(path, "wb") as output:
            output.write(b"crop")
        return True

    monkeypatch.setattr(
        cv2,
        "imwrite",
        Mock(side_effect=fake_imwrite),
    )

    monkeypatch.setattr(
        "nutrition_label_scanner.imaging.perspective.perspective_crop",
        Mock(return_value=np.zeros((50, 100, 3), dtype=np.uint8)),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ocr_completed"
    assert data["image_id"] == data["request_id"]
    assert len(data["detections"]) == 1
    assert data["detections"][0]["confidence"] == 0.98
    assert data["detections"][0]["class_name"] == "nutrition_label"
    assert data["detections"][0]["quadrilateral"] == [
        [10.0, 10.0],
        [110.0, 10.0],
        [110.0, 60.0],
        [10.0, 60.0],
    ]

    assert data["ocr_input"]["ocr"]["detections"][0]["text"] == "Energy 900 kcal"

    detector.predict.assert_called_once()
    ocr_engine.predict.assert_called_once()


def test_scan_returns_ambiguous_detection_without_running_ocr(
    tmp_path,
    monkeypatch,
):
    from nutrition_label_scanner.detection.engine import Detection

    detection = Detection(
        confidence=0.98,
        class_id=0,
        class_name="nutrition_label",
        quadrilateral=np.array(
            [[10, 10], [110, 10], [110, 60], [10, 60]],
            dtype=np.float32,
        ),
    )

    detector = SimpleNamespace(
        predict=Mock(return_value=[detection, detection]),
    )
    ocr_engine = Mock()

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    monkeypatch.setattr(
        cv2,
        "imread",
        Mock(return_value=np.zeros((200, 200, 3), dtype=np.uint8)),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ambiguous_detection"
    assert len(data["detections"]) == 2
    assert data["ocr_input"] is None

    ocr_engine.predict.assert_not_called()


def test_scan_rejects_unsupported_file_extension(tmp_path):
    detector = SimpleNamespace(predict=Mock())
    ocr_engine = Mock()

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.pdf", b"fake file content", "application/pdf")},
        )

    assert response.status_code == 415
    assert response.json()["detail"] == "Unsupported image file extension."

    assert list(tmp_path.iterdir()) == []
    detector.predict.assert_not_called()
    ocr_engine.predict.assert_not_called()


def test_scan_rejects_empty_upload(tmp_path):
    detector = SimpleNamespace(predict=Mock())
    ocr_engine = Mock()

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"", "image/jpeg")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is empty."

    workspaces = list(tmp_path.iterdir())
    assert len(workspaces) == 1
    assert list(workspaces[0].iterdir()) == []

    detector.predict.assert_not_called()
    ocr_engine.predict.assert_not_called()


def test_scan_rejects_oversized_upload(tmp_path):
    detector = SimpleNamespace(predict=Mock())
    ocr_engine = Mock()

    settings = Settings(
        _env_file=None,
        artifacts_dir=tmp_path,
        upload_max_bytes=64 * 1024 + 10,
    )

    app = create_app(
        settings,
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={
                "file": (
                    "label.jpg",
                    b"x" * (64 * 1024 + 11),
                    "image/jpeg",
                )
            },
        )

    assert response.status_code == 413
    assert response.json()["detail"] == (
        "Uploaded image exceeds the maximum allowed size."
    )

    workspaces = list(tmp_path.iterdir())
    assert len(workspaces) == 1

    uploaded_files = list(workspaces[0].iterdir())
    assert uploaded_files == []

    detector.predict.assert_not_called()
    ocr_engine.predict.assert_not_called()


def test_scan_rejects_unreadable_image(tmp_path, monkeypatch):
    detector = SimpleNamespace(predict=Mock())
    ocr_engine = Mock()

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    monkeypatch.setattr(cv2, "imread", Mock(return_value=None))

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("invalid.jpg", b"not an actual image", "image/jpeg")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == ("The uploaded file is not a readable image.")

    detector.predict.assert_not_called()
    ocr_engine.predict.assert_not_called()


def test_scan_returns_500_when_pipeline_fails(tmp_path, monkeypatch):
    from nutrition_label_scanner.pipeline import PipelineError

    detector = SimpleNamespace(
        predict=Mock(side_effect=PipelineError("Internal processing failure")),
    )
    ocr_engine = Mock()

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    monkeypatch.setattr(
        cv2,
        "imread",
        Mock(return_value=np.zeros((100, 100, 3), dtype=np.uint8)),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Nutrition-label processing failed."
    assert "Internal processing failure" not in response.text

    detector.predict.assert_called_once()
    ocr_engine.predict.assert_not_called()


@pytest.mark.parametrize(
    "read_error",
    [
        FileNotFoundError("OCR artifact missing."),
        PermissionError("OCR artifact access denied."),
        OSError("OCR artifact read failed."),
        json.JSONDecodeError("Invalid JSON", "invalid", 0),
    ],
    ids=[
        "missing-artifact",
        "permission-denied",
        "filesystem-error",
        "malformed-json",
    ],
)
def test_scan_returns_500_when_ocr_artifact_cannot_be_read(
    tmp_path,
    monkeypatch,
    read_error,
):
    from nutrition_label_scanner.pipeline import PipelineResult

    detector = SimpleNamespace(predict=Mock())
    ocr_engine = Mock()

    artifact_path = tmp_path / "ocr_input.json"

    pipeline = SimpleNamespace(
        process=Mock(
            return_value=PipelineResult(
                status="ocr_completed",
                image_id="test-image",
                detections=(),
                ocr_input_path=artifact_path,
            )
        )
    )

    monkeypatch.setattr(
        "nutrition_label_scanner.api.routes.scan.NutritionLabelPipeline",
        Mock(return_value=pipeline),
    )
    monkeypatch.setattr(
        Path,
        "read_text",
        Mock(side_effect=read_error),
    )

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == ("Could not read nutrition-label OCR results.")
    assert str(read_error) not in response.text

    pipeline.process.assert_called_once()


def test_scan_accepts_completed_pipeline_status(
    tmp_path,
    monkeypatch,
):
    from nutrition_label_scanner.pipeline import PipelineResult

    detector = SimpleNamespace(predict=Mock())
    ocr_engine = Mock()

    pipeline = SimpleNamespace(
        process=Mock(
            return_value=PipelineResult(
                status="completed",
                image_id="test-image",
                detections=(),
            )
        )
    )

    monkeypatch.setattr(
        "nutrition_label_scanner.api.routes.scan.NutritionLabelPipeline",
        Mock(return_value=pipeline),
    )

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"

    pipeline.process.assert_called_once()


def test_scan_creates_separate_workspaces_for_each_request(
    tmp_path,
    monkeypatch,
):
    detector = SimpleNamespace(predict=Mock(return_value=[]))
    ocr_engine = Mock()

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    monkeypatch.setattr(
        cv2,
        "imread",
        Mock(return_value=np.zeros((100, 100, 3), dtype=np.uint8)),
    )

    with TestClient(app) as client:
        responses = [
            client.post(
                "/api/v1/scan",
                files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
            )
            for _ in range(2)
        ]

    assert all(response.status_code == 200 for response in responses)

    request_ids = [response.json()["request_id"] for response in responses]

    assert request_ids[0] != request_ids[1]
    assert all(
        response.json()["image_id"] == request_id
        for response, request_id in zip(responses, request_ids, strict=True)
    )

    workspaces = {path.name for path in tmp_path.iterdir() if path.is_dir()}
    assert workspaces == set(request_ids)
    assert detector.predict.call_count == 2


def test_scan_closes_upload_when_workspace_creation_fails(
    tmp_path,
    monkeypatch,
):
    detector = SimpleNamespace(predict=Mock())
    ocr_engine = Mock()

    app = create_app(
        Settings(_env_file=None, artifacts_dir=tmp_path),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    closed_uploads = []
    original_close = UploadFile.close

    async def track_close(upload):
        closed_uploads.append(upload)
        await original_close(upload)

    monkeypatch.setattr(UploadFile, "close", track_close)
    monkeypatch.setattr(
        Path,
        "mkdir",
        Mock(side_effect=OSError("Workspace creation failed.")),
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/v1/scan",
            files={"file": ("label.jpg", b"fake image content", "image/jpeg")},
        )

    assert response.status_code == 500
    assert len(closed_uploads) == 2
    assert closed_uploads[0] is closed_uploads[1]
    assert closed_uploads[0].file.closed

    detector.predict.assert_not_called()
    ocr_engine.predict.assert_not_called()


def test_scan_serializes_concurrent_inference_requests(
    tmp_path,
    monkeypatch,
):
    from nutrition_label_scanner.pipeline import PipelineResult

    detector = SimpleNamespace(predict=Mock(return_value=[]))
    ocr_engine = Mock()

    first_started = Event()
    second_pipeline_created = Event()
    release_first = Event()
    second_entered = Event()

    state_lock = Lock()
    active_calls = 0
    max_active_calls = 0
    pipeline_count = 0

    def process(image_path):
        nonlocal active_calls, max_active_calls

        with state_lock:
            active_calls += 1
            max_active_calls = max(max_active_calls, active_calls)

        if not first_started.is_set():
            first_started.set()
            release_first.wait(timeout=5)

        with state_lock:
            active_calls -= 1

        return PipelineResult(
            status="no_detection",
            image_id=image_path.stem,
            detections=(),
        )

    def pipeline_factory(*args, **kwargs):
        nonlocal pipeline_count

        with state_lock:
            pipeline_count += 1
            if pipeline_count == 2:
                second_pipeline_created.set()
            if active_calls == 2:
                second_entered.set()

        return SimpleNamespace(process=process)

    monkeypatch.setattr(
        "nutrition_label_scanner.api.routes.scan.NutritionLabelPipeline",
        pipeline_factory,
    )

    app = create_app(
        Settings(
            _env_file=None,
            artifacts_dir=tmp_path,
            max_concurrent_inference=1,
        ),
        detector_factory=Mock(return_value=detector),
        ocr_factory=Mock(return_value=ocr_engine),
    )

    with (
        TestClient(app) as client,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        first_request = executor.submit(
            client.post,
            "/api/v1/scan",
            files={"file": ("first.jpg", b"first image", "image/jpeg")},
        )

        try:
            assert first_started.wait(timeout=5)

            second_request = executor.submit(
                client.post,
                "/api/v1/scan",
                files={"file": ("second.jpg", b"second image", "image/jpeg")},
            )

            assert second_pipeline_created.wait(timeout=5)

            # The second request must not enter inference while the first
            # request is still holding the semaphore.
            assert not second_entered.wait(timeout=0.2)
        finally:
            release_first.set()

        first_response = first_request.result(timeout=5)
        second_response = second_request.result(timeout=5)

    assert first_response.status_code == 200
    assert second_response.status_code == 200
    assert max_active_calls == 1
