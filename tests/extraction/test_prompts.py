import json

import pytest

from nutrition_label_scanner.extraction.base import ExtractionRequest
from nutrition_label_scanner.extraction.prompts import (
    PROMPT_VERSION,
    build_user_message,
    format_ocr_input,
    get_system_prompt,
)


def make_ocr_input():
    return {
        "contract_version": "1.0.0",
        "document": {
            "image_id": "SYNTHETIC_TEST",
            "crop_dimensions": {"width": 100, "height": 200},
            "coordinate_system": "crop_pixel_coordinates",
            "orientation_transform": "none",
        },
        "ocr": {
            "engine": "PaddleOCR",
            "engine_version": "3.7.0",
            "detections": [
                {
                    "detection_id": 0,
                    "text": "Energy",
                    "confidence": 0.99,
                    "bbox": {
                        "x_min": 1,
                        "y_min": 2,
                        "x_max": 30,
                        "y_max": 12,
                    },
                    "polygon": [
                        [1, 2],
                        [30, 2],
                        [30, 12],
                        [1, 12],
                    ],
                }
            ],
        },
    }


def test_default_prompt_version_is_supported():
    assert PROMPT_VERSION == "1.0.0"
    assert get_system_prompt()


def test_unsupported_prompt_version_is_rejected():
    with pytest.raises(ValueError, match="Unsupported prompt version"):
        get_system_prompt("999.0.0")


def test_formatter_preserves_complete_ocr_input():
    original = make_ocr_input()

    formatted = format_ocr_input(original)

    assert json.loads(formatted) == original


def test_formatter_does_not_modify_original_input():
    original = make_ocr_input()
    before = json.loads(json.dumps(original))

    format_ocr_input(original)

    assert original == before


def test_formatter_rejects_non_dictionary_input():
    with pytest.raises(TypeError, match="must be a dictionary"):
        format_ocr_input([])


def test_formatter_rejects_missing_top_level_keys():
    with pytest.raises(ValueError, match="missing top-level keys"):
        format_ocr_input({"document": {}, "ocr": {}})


@pytest.mark.parametrize("field", ["document", "ocr"])
def test_formatter_rejects_non_dictionary_sections(field):
    ocr_input = make_ocr_input()
    ocr_input[field] = []

    with pytest.raises(TypeError):
        format_ocr_input(ocr_input)


def test_formatter_rejects_non_list_detections():
    ocr_input = make_ocr_input()
    ocr_input["ocr"]["detections"] = {}

    with pytest.raises(ValueError, match="must be a list"):
        format_ocr_input(ocr_input)


def test_user_message_contains_versions_and_ocr_input():
    request = ExtractionRequest(
        ocr_input=make_ocr_input(),
        prompt_version="1.0.0",
        schema_version="1.0.0",
    )

    message = build_user_message(request)

    assert "Prompt version: 1.0.0" in message
    assert "Required output schema version: 1.0.0" in message
    assert '"text": "Energy"' in message
    assert '"confidence": 0.99' in message
    assert '"detection_id": 0' in message


def test_user_message_rejects_unsupported_prompt_version():
    request = ExtractionRequest(
        ocr_input=make_ocr_input(),
        prompt_version="999.0.0",
    )

    with pytest.raises(ValueError, match="Unsupported prompt version"):
        build_user_message(request)


def test_user_message_rejects_wrong_request_type():
    with pytest.raises(TypeError, match="ExtractionRequest"):
        build_user_message({})


def test_prompt_requires_separate_records_for_each_basis():
    prompt = " ".join(get_system_prompt().lower().split())

    assert "each nutrient record represents one nutrient at exactly one" in prompt
    assert "create a separate nutrient record for each basis" in prompt
    assert "do not combine their values into a single record" in prompt


def test_prompt_maps_crop_dimensions_to_image_dimensions():
    prompt = " ".join(get_system_prompt().lower().split())

    assert "map document.crop_dimensions to document.image_dimensions" in prompt
    assert "preserve width and height exactly" in prompt
    assert "copy the input coordinate_system value exactly" in prompt


def test_prompt_deprioritizes_daily_value_extraction():
    prompt = " ".join(get_system_prompt().lower().split())

    assert "daily-value percentages are optional information" in prompt
    assert "do not spend effort identifying, calculating, or associating" in prompt
    assert "set daily_value to null for every nutrient record" in prompt
    assert "always set daily_value to null" in prompt
    assert "prioritize accurate extraction of nutrient names" in prompt


def test_prompt_specifies_missing_information_defaults():
    prompt = " ".join(get_system_prompt().lower().split())

    assert "use null when no serving-size information is available" in prompt
    assert "use null when unavailable" in prompt
    assert "always include label_metadata as an array" in prompt
    assert "use an empty warnings array when there are no material warnings" in prompt
    assert "use an empty array for arrays with no supported entries" in prompt


def test_prompt_requires_authoritative_schema_version():
    prompt = " ".join(get_system_prompt().lower().split())

    assert 'the schema_version must be exactly "1.0.0"' in prompt
    assert "do not add properties that are not in the schema" in prompt
    assert "do not omit required properties" in prompt
