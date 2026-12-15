import pytest

from nutrition_label_scanner.extraction.validator import (
    ExtractionValidationError,
    validate_extraction,
)


def make_valid_extraction():
    """Return a synthetic extraction that satisfies schema v1.0.0."""

    return {
        "schema_version": "1.0.0",
        "document": {
            "document_id": "SYNTHETIC_TEST_001",
            "image_dimensions": {
                "width": 950,
                "height": 1150,
            },
            "coordinate_system": "crop_pixels",
            "serving_information": {
                "serving_size": {
                    "quantity": 100,
                    "unit": "g",
                    "original_text": "100 g",
                },
                "servings_per_package": None,
            },
            "label_metadata": [],
        },
        "nutrients": [
            {
                "original_name": "Energy",
                "normalized_name": "energy",
                "value": 250.0,
                "unit": "kcal",
                "basis": {
                    "type": "per_100g",
                    "quantity": 100,
                    "unit": "g",
                    "original_text": "per 100 g",
                },
                "daily_value": None,
                "source_detection_ids": [1, 2],
                "value_source_detection_ids": [2],
                "daily_value_source_detection_ids": [],
                "status": "extracted",
                "notes": None,
            }
        ],
        "extraction": {
            "status": "complete",
            "warnings": [],
        },
    }


def test_valid_extraction_passes_validation():
    result = make_valid_extraction()

    validated = validate_extraction(result)

    assert validated is result


def test_missing_required_field_is_rejected():
    result = make_valid_extraction()
    del result["document"]["document_id"]

    with pytest.raises(ExtractionValidationError) as exc_info:
        validate_extraction(result)

    assert "document_id" in str(exc_info.value)


def test_invalid_nutrient_status_is_rejected():
    result = make_valid_extraction()
    result["nutrients"][0]["status"] = "unknown"

    with pytest.raises(ExtractionValidationError) as exc_info:
        validate_extraction(result)

    assert "unknown" in str(exc_info.value)


def test_extracted_nutrient_with_null_value_is_rejected():
    result = make_valid_extraction()
    result["nutrients"][0]["value"] = None

    with pytest.raises(ExtractionValidationError):
        validate_extraction(result)


@pytest.mark.parametrize("status", ["ambiguous", "unreadable"])
def test_uncertain_nutrient_with_numeric_value_is_rejected(status):
    result = make_valid_extraction()
    result["nutrients"][0]["status"] = status

    with pytest.raises(ExtractionValidationError):
        validate_extraction(result)


def test_unexpected_nutrient_field_is_rejected():
    result = make_valid_extraction()
    result["nutrients"][0]["estimated_confidence"] = 0.95

    with pytest.raises(ExtractionValidationError) as exc_info:
        validate_extraction(result)

    assert "estimated_confidence" in str(exc_info.value)


def test_multiple_validation_errors_are_reported_together():
    result = make_valid_extraction()

    del result["document"]["document_id"]
    result["nutrients"][0]["status"] = "unknown"

    with pytest.raises(ExtractionValidationError) as exc_info:
        validate_extraction(result)

    errors = exc_info.value.errors

    assert len(errors) >= 2
    assert any("document_id" in error for error in errors)
    assert any("unknown" in error for error in errors)
