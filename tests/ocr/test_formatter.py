import numpy as np
import pytest

from nutrition_label_scanner.ocr.formatter import build_ocr_input


@pytest.fixture
def formatter_metadata():
    return {
        "image_id": "IMG_TEST",
        "crop_width": 200,
        "crop_height": 100,
        "orientation_transform": "perspective_correction",
        "detection_model": "PP-OCRv6_medium_det",
        "recognition_model": "PP-OCRv6_medium_rec",
        "engine_version": "3.7.0",
        "model_settings": {
            "use_doc_orientation_classify": True,
            "use_doc_unwarping": False,
            "use_textline_orientation": True,
        },
    }


@pytest.fixture
def sample_ocr_result():
    return {
        "rec_texts": ["Energy 900 kcal"],
        "rec_scores": np.array([0.98]),
        "rec_boxes": np.array([[10, 20, 100, 40]]),
        "rec_polys": np.array([[[10, 20], [100, 20], [100, 40], [10, 40]]]),
    }


def test_builds_standardized_ocr_input(formatter_metadata, sample_ocr_result):
    result = build_ocr_input(sample_ocr_result, **formatter_metadata)

    assert result["contract_version"] == "1.0.0"
    assert result["document"]["image_id"] == "IMG_TEST"
    assert result["document"]["crop_dimensions"] == {
        "width": 200,
        "height": 100,
    }
    assert result["document"]["orientation_transform"] == "perspective_correction"
    assert result["document"]["document_orientation_angle"] is None

    detection = result["ocr"]["detections"][0]
    assert detection["detection_id"] == 0
    assert detection["text"] == "Energy 900 kcal"
    assert detection["confidence"] == pytest.approx(0.98)
    assert detection["bbox"] == {
        "x_min": 10,
        "y_min": 20,
        "x_max": 100,
        "y_max": 40,
    }
    assert detection["polygon"] == [
        [10, 20],
        [100, 20],
        [100, 40],
        [10, 40],
    ]


def test_does_not_modify_original_ocr_result(formatter_metadata, sample_ocr_result):
    original_texts = sample_ocr_result["rec_texts"].copy()
    original_scores = sample_ocr_result["rec_scores"].copy()
    original_boxes = sample_ocr_result["rec_boxes"].copy()
    original_polys = sample_ocr_result["rec_polys"].copy()

    build_ocr_input(sample_ocr_result, **formatter_metadata)

    assert sample_ocr_result["rec_texts"] == original_texts
    np.testing.assert_array_equal(sample_ocr_result["rec_scores"], original_scores)
    np.testing.assert_array_equal(sample_ocr_result["rec_boxes"], original_boxes)
    np.testing.assert_array_equal(sample_ocr_result["rec_polys"], original_polys)


def test_rejects_missing_required_field(formatter_metadata, sample_ocr_result):
    del sample_ocr_result["rec_scores"]

    with pytest.raises(KeyError, match="rec_scores"):
        build_ocr_input(sample_ocr_result, **formatter_metadata)


def test_rejects_confidence_outside_valid_range(formatter_metadata, sample_ocr_result):
    sample_ocr_result["rec_scores"] = np.array([1.5])

    with pytest.raises(ValueError, match="invalid confidence"):
        build_ocr_input(sample_ocr_result, **formatter_metadata)


def test_rejects_bounding_box_outside_crop(formatter_metadata, sample_ocr_result):
    sample_ocr_result["rec_boxes"] = np.array([[10, 20, 250, 40]])

    with pytest.raises(ValueError, match="exceeds crop dimensions"):
        build_ocr_input(sample_ocr_result, **formatter_metadata)


def test_rejects_invalid_polygon_shape(formatter_metadata, sample_ocr_result):
    sample_ocr_result["rec_polys"] = np.array([[[10, 20], [100, 20], [100, 40]]])

    with pytest.raises(ValueError, match="rec_polys must have shape"):
        build_ocr_input(sample_ocr_result, **formatter_metadata)


def test_accepts_empty_ocr_result(formatter_metadata):
    empty_result = {
        "rec_texts": [],
        "rec_scores": np.array([]),
        "rec_boxes": np.empty((0, 4)),
        "rec_polys": np.empty((0, 4, 2)),
    }

    result = build_ocr_input(empty_result, **formatter_metadata)

    assert result["ocr"]["detections"] == []


def test_preserves_document_orientation_angle(formatter_metadata, sample_ocr_result):
    result = build_ocr_input(
        sample_ocr_result,
        document_orientation_angle=90,
        **formatter_metadata,
    )

    assert result["document"]["document_orientation_angle"] == 90
    assert result["document"]["orientation_transform"] == "perspective_correction"


def test_orientation_angle_defaults_to_none(formatter_metadata, sample_ocr_result):
    result = build_ocr_input(sample_ocr_result, **formatter_metadata)

    assert result["document"]["document_orientation_angle"] is None


@pytest.mark.parametrize("angle", [45, -90, 360, True, False, "90"])
def test_rejects_invalid_document_orientation_angle(
    formatter_metadata, sample_ocr_result, angle
):
    with pytest.raises(ValueError, match="document_orientation_angle"):
        build_ocr_input(
            sample_ocr_result,
            document_orientation_angle=angle,
            **formatter_metadata,
        )
