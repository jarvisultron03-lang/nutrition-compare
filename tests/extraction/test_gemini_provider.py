import json
from types import SimpleNamespace
from typing import cast

import pytest

from nutrition_label_scanner.extraction.base import ExtractionRequest
from nutrition_label_scanner.extraction.providers.gemini_provider import (
    GeminiExtractionError,
    GeminiIncompleteResponseError,
    GeminiNutritionExtractor,
    GeminiResponseParsingError,
)
from nutrition_label_scanner.extraction.validator import ExtractionValidationError


def make_valid_extraction():
    return {
        "schema_version": "1.0.0",
        "document": {
            "document_id": "SYNTHETIC_TEST_001",
            "image_dimensions": {"width": 950, "height": 1150},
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


def make_request():
    return ExtractionRequest(
        ocr_input={
            "contract_version": "1.0.0",
            "document": {},
            "ocr": {"detections": []},
        }
    )


class MockModels:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.kwargs = None

    def generate_content(self, **kwargs):
        self.kwargs = kwargs

        if self.error is not None:
            raise self.error

        return self.response


class MockClient:
    def __init__(self, response=None, error=None):
        self.models = MockModels(response=response, error=error)


def make_response(result):
    return SimpleNamespace(
        text=json.dumps(result),
        response_id="gemini_test_123",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=200,
            total_token_count=300,
        ),
    )


def test_constructor_accepts_injected_client():
    client = MockClient()

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    assert extractor.model == "gemini-test-model"
    assert extractor.client is client


@pytest.mark.parametrize("model", ["", " ", "\t", "\n"])
def test_constructor_rejects_empty_model(model):
    with pytest.raises(ValueError, match="non-empty string"):
        GeminiNutritionExtractor(model=model, client=MockClient())


def test_constructor_rejects_non_string_model():
    with pytest.raises(ValueError, match="non-empty string"):
        GeminiNutritionExtractor(
            model=cast(str, 123),
            client=MockClient(),
        )


def test_extract_rejects_invalid_request():
    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=MockClient(),
    )

    with pytest.raises(TypeError, match="ExtractionRequest instance"):
        extractor.extract(cast(ExtractionRequest, None))


def test_extract_returns_valid_extraction_response():
    expected_result = make_valid_extraction()
    client = MockClient(response=make_response(expected_result))

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    response = extractor.extract(make_request())

    assert response.result == expected_result
    assert response.provider == "gemini"
    assert response.model == "gemini-test-model"
    assert response.request_id == "gemini_test_123"

    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 200
    assert response.usage.total_tokens == 300

    api_kwargs = client.models.kwargs

    assert api_kwargs["model"] == "gemini-test-model"
    assert isinstance(api_kwargs["contents"], str)
    assert isinstance(api_kwargs["config"]["system_instruction"], str)
    assert api_kwargs["config"]["response_mime_type"] == "application/json"
    assert "response_schema" not in api_kwargs["config"]


def test_extract_raises_error_on_api_failure():
    client = MockClient(error=RuntimeError("Synthetic API failure"))

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    with pytest.raises(GeminiExtractionError, match="API request failed"):
        extractor.extract(make_request())


def test_extract_raises_error_on_empty_response():
    client = MockClient(response=SimpleNamespace(text="  "))

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    with pytest.raises(GeminiResponseParsingError, match="no structured output"):
        extractor.extract(make_request())


def test_extract_raises_error_on_invalid_json():
    client = MockClient(response=SimpleNamespace(text="{invalid json"))

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    with pytest.raises(GeminiResponseParsingError, match="invalid JSON"):
        extractor.extract(make_request())


def test_extract_raises_error_on_max_tokens():
    response = SimpleNamespace(
        text='{"schema_version":',
        candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
    )
    client = MockClient(response=response)

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    with pytest.raises(GeminiIncompleteResponseError, match="token limit"):
        extractor.extract(make_request())


def test_extract_validates_model_output():
    invalid_result = make_valid_extraction()
    invalid_result["nutrients"][0]["value"] = None

    client = MockClient(response=make_response(invalid_result))

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    with pytest.raises(ExtractionValidationError):
        extractor.extract(make_request())


def test_extract_rejects_unsupported_schema_version():
    client = MockClient(response=make_response(make_valid_extraction()))

    extractor = GeminiNutritionExtractor(
        model="gemini-test-model",
        client=client,
    )

    request = ExtractionRequest(
        ocr_input=make_request().ocr_input,
        schema_version="999.0.0",
    )

    with pytest.raises(ValueError, match="Unsupported schema version"):
        extractor.extract(request)

    assert client.models.kwargs is None
