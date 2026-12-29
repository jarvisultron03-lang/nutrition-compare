import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from nutrition_label_scanner.detection.engine import Detection
from nutrition_label_scanner.pipeline import (
    ArtifactExistsError,
    ImageReadError,
    NutritionLabelPipeline,
    PipelineError,
)


@pytest.fixture
def input_image(tmp_path):
    image_path = tmp_path / "IMG_TEST.jpg"
    image_path.write_bytes(b"mock image")
    return image_path


@pytest.fixture
def sample_detection():
    return Detection(
        confidence=0.98,
        class_id=0,
        class_name="nutrition_label",
        quadrilateral=np.array(
            [
                [10, 10],
                [110, 10],
                [110, 60],
                [10, 60],
            ],
            dtype=np.float32,
        ),
    )


@pytest.fixture
def sample_crop():
    return np.zeros((50, 100, 3), dtype=np.uint8)


@pytest.fixture
def sample_ocr_inference():
    return SimpleNamespace(
        result={
            "rec_texts": ["Energy 900 kcal"],
            "rec_scores": np.array([0.98]),
            "rec_boxes": np.array([[10, 10, 90, 30]]),
            "rec_polys": np.array([[[10, 10], [90, 10], [90, 30], [10, 30]]]),
        },
        document_orientation_angle=90,
    )


@pytest.fixture
def pipeline_dependencies(sample_detection, sample_ocr_inference):
    detector = SimpleNamespace(predict=Mock(return_value=[sample_detection]))

    ocr_engine = SimpleNamespace(
        predict=Mock(return_value=sample_ocr_inference),
        detection_model="PP-OCRv6_medium_det",
        recognition_model="PP-OCRv6_medium_rec",
        engine_version="3.7.0",
        model_settings={
            "use_doc_orientation_classify": True,
            "use_doc_unwarping": False,
            "use_textline_orientation": True,
        },
    )

    extractor = Mock()

    return detector, ocr_engine, extractor


@pytest.fixture
def mock_image_operations(monkeypatch, sample_crop):
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    imread = Mock(return_value=image)
    imwrite = Mock(
        side_effect=lambda path, crop: Path(path).write_bytes(b"mock crop") > 0
    )
    perspective = Mock(return_value=sample_crop)

    monkeypatch.setattr(cv2, "imread", imread)
    monkeypatch.setattr(cv2, "imwrite", imwrite)

    monkeypatch.setattr(
        "nutrition_label_scanner.imaging.perspective.perspective_crop",
        perspective,
    )

    return SimpleNamespace(
        image=image,
        imread=imread,
        imwrite=imwrite,
        perspective=perspective,
    )


def make_pipeline(dependencies, output_dir):
    detector, ocr_engine, _extractor = dependencies

    # These tests cover the OCR-only mode. Extraction has a dedicated test.
    return NutritionLabelPipeline(
        detector,
        ocr_engine,
        None,
        output_dir=output_dir,
    )


def test_returns_no_detection_without_running_ocr(
    input_image,
    pipeline_dependencies,
    mock_image_operations,
    tmp_path,
):
    detector, ocr_engine, extractor = pipeline_dependencies
    detector.predict.return_value = []

    pipeline = make_pipeline(pipeline_dependencies, tmp_path / "output")

    result = pipeline.process(input_image)

    assert result.status == "no_detection"
    assert result.image_id == "IMG_TEST"
    assert result.detections == ()

    ocr_engine.predict.assert_not_called()
    mock_image_operations.perspective.assert_not_called()
    extractor.assert_not_called()


def test_returns_ambiguous_detection_without_running_ocr(
    input_image,
    pipeline_dependencies,
    mock_image_operations,
    sample_detection,
    tmp_path,
):
    detector, ocr_engine, extractor = pipeline_dependencies
    detector.predict.return_value = [sample_detection, sample_detection]

    pipeline = make_pipeline(pipeline_dependencies, tmp_path / "output")

    result = pipeline.process(input_image)

    assert result.status == "ambiguous_detection"
    assert len(result.detections) == 2

    ocr_engine.predict.assert_not_called()
    mock_image_operations.perspective.assert_not_called()
    extractor.assert_not_called()


def test_processes_single_detection_and_saves_ocr_input(
    input_image,
    pipeline_dependencies,
    mock_image_operations,
    tmp_path,
):
    _, ocr_engine, extractor = pipeline_dependencies
    output_dir = tmp_path / "output"

    pipeline = make_pipeline(pipeline_dependencies, output_dir)

    result = pipeline.process(input_image)

    assert result.status == "ocr_completed"
    assert result.image_id == "IMG_TEST"
    assert len(result.detections) == 1

    assert result.crop_path == output_dir / "IMG_TEST_nutrition_crop.jpg"
    assert result.ocr_input_path == output_dir / "IMG_TEST_ocr_input_v1.json"

    assert result.crop_path.is_file()
    assert result.ocr_input_path.is_file()

    mock_image_operations.perspective.assert_called_once()
    mock_image_operations.imwrite.assert_called_once()
    ocr_engine.predict.assert_called_once_with(result.crop_path)

    saved_ocr_input = json.loads(result.ocr_input_path.read_text())

    assert saved_ocr_input["document"]["image_id"] == "IMG_TEST"
    assert saved_ocr_input["document"]["orientation_transform"] == (
        "perspective_correction"
    )
    assert saved_ocr_input["document"]["document_orientation_angle"] == 90
    assert saved_ocr_input["ocr"]["detections"][0]["text"] == "Energy 900 kcal"

    extractor.assert_not_called()


@pytest.mark.parametrize(
    "artifact_name",
    [
        "IMG_TEST_nutrition_crop.jpg",
        "IMG_TEST_ocr_input_v1.json",
        "IMG_TEST_extraction_v1.json",
    ],
)
def test_rejects_existing_artifact_without_overwriting(
    input_image,
    pipeline_dependencies,
    mock_image_operations,
    tmp_path,
    artifact_name,
):
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    existing_artifact = output_dir / artifact_name
    existing_artifact.write_bytes(b"original content")

    pipeline = make_pipeline(pipeline_dependencies, output_dir)

    with pytest.raises(ArtifactExistsError):
        pipeline.process(input_image)

    assert existing_artifact.read_bytes() == b"original content"
    mock_image_operations.perspective.assert_not_called()


def test_raises_image_read_error_when_image_cannot_be_decoded(
    input_image,
    pipeline_dependencies,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(cv2, "imread", Mock(return_value=None))

    pipeline = make_pipeline(pipeline_dependencies, tmp_path / "output")

    with pytest.raises(ImageReadError, match="Could not read input image"):
        pipeline.process(input_image)

    detector, ocr_engine, extractor = pipeline_dependencies

    detector.predict.assert_not_called()
    ocr_engine.predict.assert_not_called()
    extractor.assert_not_called()


def test_raises_file_not_found_for_missing_input(
    pipeline_dependencies,
    tmp_path,
):
    pipeline = make_pipeline(pipeline_dependencies, tmp_path / "output")

    with pytest.raises(FileNotFoundError, match="Input image not found"):
        pipeline.process(tmp_path / "missing.jpg")

    detector, ocr_engine, extractor = pipeline_dependencies

    detector.predict.assert_not_called()
    ocr_engine.predict.assert_not_called()
    extractor.assert_not_called()


def test_raises_pipeline_error_when_crop_cannot_be_saved(
    input_image,
    pipeline_dependencies,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(cv2, "imread", Mock(return_value=np.zeros((200, 200, 3))))

    monkeypatch.setattr(cv2, "imwrite", Mock(return_value=False))

    monkeypatch.setattr(
        "nutrition_label_scanner.imaging.perspective.perspective_crop",
        Mock(return_value=np.zeros((50, 100, 3))),
    )

    _, ocr_engine, extractor = pipeline_dependencies
    pipeline = make_pipeline(pipeline_dependencies, tmp_path / "output")

    with pytest.raises(PipelineError, match="Could not save"):
        pipeline.process(input_image)

    ocr_engine.predict.assert_not_called()
    extractor.assert_not_called()


def test_ocr_failure_does_not_report_success(
    input_image,
    pipeline_dependencies,
    mock_image_operations,
    tmp_path,
):
    _, ocr_engine, extractor = pipeline_dependencies
    ocr_engine.predict.side_effect = RuntimeError("Mock OCR failure")

    output_dir = tmp_path / "output"
    pipeline = make_pipeline(pipeline_dependencies, output_dir)

    with pytest.raises(RuntimeError, match="Mock OCR failure"):
        pipeline.process(input_image)

    # The crop is retained for debugging, but no OCR JSON is produced.
    assert (output_dir / "IMG_TEST_nutrition_crop.jpg").is_file()
    assert not (output_dir / "IMG_TEST_ocr_input_v1.json").exists()

    extractor.assert_not_called()


def test_runs_structured_extraction_when_extractor_is_configured(
    input_image, pipeline_dependencies, mock_image_operations, tmp_path
):
    from nutrition_label_scanner.extraction.base import ExtractionResponse

    detector, ocr_engine, _ = pipeline_dependencies
    extraction_result = {"schema_version": "1.0.0", "nutrients": []}
    extractor = Mock()
    extractor.extract.return_value = ExtractionResponse(
        result=extraction_result, provider="openai", model="test-model"
    )
    pipeline = NutritionLabelPipeline(
        detector, ocr_engine, extractor, output_dir=tmp_path / "output"
    )

    result = pipeline.process(input_image)

    assert result.status == "completed"
    assert result.extraction_response.result == extraction_result
    assert result.extraction_path.is_file()
    assert json.loads(result.extraction_path.read_text()) == extraction_result
    extractor.extract.assert_called_once()
