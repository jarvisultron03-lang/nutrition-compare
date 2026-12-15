from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from nutrition_label_scanner.detection import engine as engine_module
from nutrition_label_scanner.detection.engine import YOLOOBBDetector


@pytest.fixture
def mock_yolo(monkeypatch, tmp_path):
    weights_path = tmp_path / "best.pt"
    weights_path.touch()

    mock_model = Mock()
    mock_model.names = {0: "nutrition_label", 1: "other"}

    mock_yolo_class = Mock(return_value=mock_model)
    monkeypatch.setattr(engine_module, "YOLO", mock_yolo_class)

    return weights_path, mock_yolo_class, mock_model


def make_obb_result(points, confidences, class_ids):
    points_array = np.asarray(points, dtype=np.float32)

    centers = points_array.mean(axis=1)

    widths = np.linalg.norm(
        points_array[:, 1] - points_array[:, 0],
        axis=1,
    )
    heights = np.linalg.norm(
        points_array[:, 2] - points_array[:, 1],
        axis=1,
    )

    angles = np.arctan2(
        points_array[:, 1, 1] - points_array[:, 0, 1],
        points_array[:, 1, 0] - points_array[:, 0, 0],
    )

    obb_data = np.column_stack(
        [
            centers,
            widths,
            heights,
            angles,
            confidences,
            class_ids,
        ]
    ).astype(np.float32)

    return Results(
        orig_img=np.zeros((200, 200, 3), dtype=np.uint8),
        path="image.jpg",
        names={0: "nutrition_label", 1: "other"},
        obb=torch.from_numpy(obb_data),
    )


def make_malformed_obb_result():
    """Create a result with malformed OBB coordinates for validation tests."""
    result = Results(
        orig_img=np.zeros((200, 200, 3), dtype=np.uint8),
        path="image.jpg",
        names={0: "nutrition_label", 1: "other"},
        obb=torch.tensor(
            [[10, 10, 110, 10, 110, 90, 0.98, 0]],
            dtype=torch.float32,
        ),
    )

    obb = result.obb
    assert obb is not None

    # Replace the normal eight-corner property with malformed coordinates.
    cast(Mock, obb).xyxyxyxy = np.asarray(
        [[[10, 10], [110, 10], [110, 90]]],
        dtype=np.float32,
    )

    return result


def test_initializes_yolo_with_weights(mock_yolo):
    weights_path, yolo_class, _ = mock_yolo

    YOLOOBBDetector(weights_path)

    yolo_class.assert_called_once_with(str(weights_path))


def test_supports_list_class_names(mock_yolo):
    weights_path, _, mock_model = mock_yolo
    mock_model.names = ["nutrition_label", "other"]

    detector = YOLOOBBDetector(weights_path)

    assert detector._nutrition_label_class_id == 0


def test_rejects_missing_weights(tmp_path, monkeypatch):
    yolo_class = Mock()
    monkeypatch.setattr(engine_module, "YOLO", yolo_class)

    with pytest.raises(FileNotFoundError, match="weights file not found"):
        YOLOOBBDetector(tmp_path / "missing.pt")

    yolo_class.assert_not_called()


def test_rejects_model_without_nutrition_label_class(mock_yolo):
    weights_path, _, mock_model = mock_yolo
    mock_model.names = {0: "barcode", 1: "other"}

    with pytest.raises(ValueError, match="does not contain"):
        YOLOOBBDetector(weights_path)


def test_rejects_invalid_confidence_threshold(mock_yolo):
    weights_path, _, _ = mock_yolo

    with pytest.raises(ValueError, match="Confidence threshold"):
        YOLOOBBDetector(weights_path, confidence_threshold=1.5)


def test_predict_rejects_missing_image(mock_yolo, tmp_path):
    weights_path, _, mock_model = mock_yolo
    detector = YOLOOBBDetector(weights_path)

    with pytest.raises(FileNotFoundError, match="Detection input image not found"):
        detector.predict(tmp_path / "missing.jpg")

    mock_model.predict.assert_not_called()


def test_predict_returns_empty_list_when_no_obb(mock_yolo, tmp_path):
    weights_path, _, mock_model = mock_yolo

    image_path = tmp_path / "image.jpg"
    image_path.touch()

    result = Results(
        orig_img=np.zeros((200, 200, 3), dtype=np.uint8),
        path="image.jpg",
        names={0: "nutrition_label", 1: "other"},
        obb=None,
    )
    mock_model.predict.return_value = [result]

    detections = YOLOOBBDetector(weights_path).predict(image_path)

    assert detections == []


def test_predict_returns_all_nutrition_label_detections(mock_yolo, tmp_path):
    weights_path, _, mock_model = mock_yolo

    image_path = tmp_path / "image.jpg"
    image_path.touch()

    points = [
        [[10, 10], [110, 10], [110, 90], [10, 90]],
        [[20, 20], [120, 20], [120, 100], [20, 100]],
        [[30, 30], [130, 30], [130, 110], [30, 110]],
    ]

    mock_model.predict.return_value = [
        make_obb_result(
            points,
            [0.98, 0.85, 0.75],
            [0, 1, 0],
        )
    ]

    detector = YOLOOBBDetector(weights_path)
    detections = detector.predict(image_path)

    assert len(detections) == 2
    assert all(detection.class_name == "nutrition_label" for detection in detections)
    assert [detection.confidence for detection in detections] == pytest.approx(
        [0.98, 0.75]
    )
    assert all(detection.class_id == 0 for detection in detections)

    np.testing.assert_allclose(
        detections[0].quadrilateral,
        np.asarray(points[0], dtype=np.float32),
    )


def test_predict_rejects_multiple_prediction_results(mock_yolo, tmp_path):
    weights_path, _, mock_model = mock_yolo

    image_path = tmp_path / "image.jpg"
    image_path.touch()

    mock_model.predict.return_value = [Mock(), Mock()]

    with pytest.raises(RuntimeError, match="received 2"):
        YOLOOBBDetector(weights_path).predict(image_path)


def test_predict_rejects_unknown_class_id(mock_yolo, tmp_path):
    weights_path, _, mock_model = mock_yolo

    image_path = tmp_path / "image.jpg"
    image_path.touch()

    mock_model.predict.return_value = [
        make_obb_result(
            [[[10, 10], [110, 10], [110, 90], [10, 90]]],
            [0.98],
            [5],
        )
    ]

    with pytest.raises(RuntimeError, match="unknown class ID"):
        YOLOOBBDetector(weights_path).predict(image_path)


def test_predict_rejects_invalid_quadrilateral_shape(mock_yolo, tmp_path):
    weights_path, _, mock_model = mock_yolo

    image_path = tmp_path / "image.jpg"
    image_path.touch()

    mock_model.predict.return_value = [make_malformed_obb_result()]

    with pytest.raises(RuntimeError, match="invalid OBB quadrilateral"):
        YOLOOBBDetector(weights_path).predict(image_path)


def test_predict_rejects_non_finite_coordinates(mock_yolo, tmp_path):
    weights_path, _, mock_model = mock_yolo

    image_path = tmp_path / "image.jpg"
    image_path.touch()

    mock_model.predict.return_value = [
        make_obb_result(
            [[[10, 10], [110, 10], [110, 90], [np.nan, 90]]],
            [0.98],
            [0],
        )
    ]

    with pytest.raises(RuntimeError, match="non-finite"):
        YOLOOBBDetector(weights_path).predict(image_path)
