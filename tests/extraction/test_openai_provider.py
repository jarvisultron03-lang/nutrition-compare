import json
from types import SimpleNamespace
from typing import cast

import httpx2
import pytest
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from nutrition_label_scanner.extraction.base import ExtractionRequest
from nutrition_label_scanner.extraction.providers.openai_provider import (
    OpenAIAPIError,
    OpenAIAuthenticationError,
    OpenAIIncompleteResponseError,
    OpenAINetworkError,
    OpenAINutritionExtractor,
    OpenAIRateLimitError,
    OpenAIRefusalError,
    OpenAIRequestError,
    OpenAIResponseFailedError,
    OpenAIResponseParsingError,
    OpenAIServerError,
)
from nutrition_label_scanner.extraction.validator import ExtractionValidationError


def make_valid_extraction():
    """Return a synthetic extraction satisfying schema v1.0.0."""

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
    """Return a minimal structurally valid OCR request."""

    return ExtractionRequest(
        ocr_input={
            "contract_version": "1.0.0",
            "document": {},
            "ocr": {
                "detections": [],
            },
        }
    )


def make_mock_response(result):
    """Build a mock completed Responses API response."""

    return SimpleNamespace(
        id="resp_test_123",
        status="completed",
        output_text=json.dumps(result),
        output=[],
        usage=SimpleNamespace(
            input_tokens=100,
            output_tokens=200,
            total_tokens=300,
        ),
    )


def make_sdk_exception(exception_type, status_code=None):
    """Construct a synthetic OpenAI SDK exception for testing."""

    request = httpx2.Request(
        "POST",
        "https://api.openai.com/v1/responses",
    )

    if exception_type is APITimeoutError:
        return APITimeoutError(request=request)

    if exception_type is APIConnectionError:
        return APIConnectionError(request=request)

    if status_code is None:
        raise ValueError("status_code is required for HTTP status exceptions.")

    response = httpx2.Response(
        status_code=status_code,
        request=request,
    )

    return exception_type(
        "Synthetic API error",
        response=response,
        body=None,
    )


def test_constructor_accepts_injected_client():
    mock_client = object()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=mock_client,
    )

    assert extractor.model == "gpt-test-model"
    assert extractor.client is mock_client


@pytest.mark.parametrize("model", ["", " ", "\t", "\n"])
def test_constructor_rejects_empty_model(model):
    with pytest.raises(ValueError, match="non-empty string"):
        OpenAINutritionExtractor(
            model=model,
            client=object(),
        )


def test_constructor_rejects_non_string_model():
    with pytest.raises(ValueError, match="non-empty string"):
        OpenAINutritionExtractor(
            model=cast(str, 123),
            client=object(),
        )


def test_extract_rejects_invalid_request():
    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=object(),
    )

    with pytest.raises(
        TypeError,
        match="ExtractionRequest instance",
    ):
        extractor.extract(cast(ExtractionRequest, None))


def test_extract_returns_valid_extraction_response():
    expected_result = make_valid_extraction()
    mock_response = make_mock_response(expected_result)

    class MockResponses:
        def create(self, **kwargs):
            self.kwargs = kwargs
            return mock_response

    class MockClient:
        def __init__(self):
            self.responses = MockResponses()

    mock_client = MockClient()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=mock_client,
    )

    response = extractor.extract(make_request())

    assert response.result == expected_result
    assert response.provider == "openai"
    assert response.model == "gpt-test-model"
    assert response.request_id == "resp_test_123"

    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 200
    assert response.usage.total_tokens == 300

    # Verify that the Responses API received the expected request structure.
    api_kwargs = mock_client.responses.kwargs

    assert api_kwargs["model"] == "gpt-test-model"
    assert isinstance(api_kwargs["instructions"], str)
    assert isinstance(api_kwargs["input"], str)

    assert api_kwargs["text"]["format"]["type"] == "json_schema"
    assert api_kwargs["text"]["format"]["strict"] is True
    assert api_kwargs["text"]["format"]["name"] == "nutrition_extraction"


def test_extract_raises_error_on_refusal():
    mock_response = SimpleNamespace(
        id="resp_refusal_123",
        status="completed",
        output_text="",
        output=[
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="refusal",
                        refusal="The request was refused.",
                    )
                ]
            )
        ],
        usage=None,
    )

    class MockResponses:
        def create(self, **kwargs):
            return mock_response

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    with pytest.raises(
        OpenAIRefusalError,
        match="The request was refused",
    ):
        extractor.extract(make_request())


def test_extract_raises_error_on_incomplete_response():
    mock_response = SimpleNamespace(
        id="resp_incomplete_123",
        status="incomplete",
        incomplete_details=SimpleNamespace(reason="max_output_tokens"),
        output_text='{"schema_version":',
        output=[],
        usage=None,
    )

    class MockResponses:
        def create(self, **kwargs):
            return mock_response

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    with pytest.raises(
        OpenAIIncompleteResponseError,
        match="max_output_tokens",
    ):
        extractor.extract(make_request())


def test_extract_raises_error_on_invalid_json():
    mock_response = SimpleNamespace(
        id="resp_invalid_json_123",
        status="completed",
        output_text='{"schema_version": invalid json}',
        output=[],
        usage=None,
    )

    class MockResponses:
        def create(self, **kwargs):
            return mock_response

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    with pytest.raises(
        OpenAIResponseParsingError,
        match="invalid JSON",
    ):
        extractor.extract(make_request())


@pytest.mark.parametrize(
    "output_text",
    [None, "", "   ", 123],
)
def test_extract_raises_error_when_output_text_is_missing(output_text):
    mock_response = SimpleNamespace(
        id="resp_empty_123",
        status="completed",
        output_text=output_text,
        output=[],
        usage=None,
    )

    class MockResponses:
        def create(self, **kwargs):
            return mock_response

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    with pytest.raises(
        OpenAIResponseParsingError,
        match="no structured output text",
    ):
        extractor.extract(make_request())


def test_extract_rejects_output_that_fails_authoritative_validation():
    invalid_result = make_valid_extraction()

    # An extracted nutrient cannot have a null value.
    invalid_result["nutrients"][0]["value"] = None

    mock_response = make_mock_response(invalid_result)

    class MockResponses:
        def create(self, **kwargs):
            return mock_response

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    with pytest.raises(ExtractionValidationError):
        extractor.extract(make_request())


def test_extract_rejects_unsupported_schema_version_before_api_call():
    class MockResponses:
        def create(self, **kwargs):
            pytest.fail("API must not be called for an unsupported schema version.")

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    request = ExtractionRequest(
        ocr_input={
            "contract_version": "1.0.0",
            "document": {},
            "ocr": {"detections": []},
        },
        schema_version="2.0.0",
    )

    with pytest.raises(ValueError, match="Unsupported schema version"):
        extractor.extract(request)


def test_extract_rejects_unsupported_prompt_version_before_api_call():
    class MockResponses:
        def create(self, **kwargs):
            pytest.fail("API must not be called for an unsupported prompt version.")

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    request = ExtractionRequest(
        ocr_input={
            "contract_version": "1.0.0",
            "document": {},
            "ocr": {"detections": []},
        },
        prompt_version="2.0.0",
    )

    with pytest.raises(ValueError):
        extractor.extract(request)


def test_extract_raises_error_on_failed_response():
    mock_response = SimpleNamespace(
        id="resp_failed_123",
        status="failed",
        error=SimpleNamespace(
            code="server_error",
            message="An internal server error occurred.",
        ),
        output=[],
        usage=None,
    )

    class MockResponses:
        def create(self, **kwargs):
            return mock_response

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    with pytest.raises(
        OpenAIResponseFailedError,
        match="server_error",
    ):
        extractor.extract(make_request())


def test_constructor_configures_default_openai_client(monkeypatch):
    captured_kwargs = {}
    mock_client = object()

    def mock_openai_constructor(**kwargs):
        captured_kwargs.update(kwargs)
        return mock_client

    monkeypatch.setattr("openai.OpenAI", mock_openai_constructor)

    extractor = OpenAINutritionExtractor(
        model="test-model",
        timeout=30.0,
        max_retries=4,
    )

    assert extractor.client is mock_client
    assert captured_kwargs == {
        "timeout": 30.0,
        "max_retries": 4,
    }


@pytest.mark.parametrize(
    ("sdk_error_type", "status_code", "expected_error"),
    [
        (APITimeoutError, None, OpenAINetworkError),
        (APIConnectionError, None, OpenAINetworkError),
        (RateLimitError, 429, OpenAIRateLimitError),
        (AuthenticationError, 401, OpenAIAuthenticationError),
        (BadRequestError, 400, OpenAIRequestError),
        (APIStatusError, 500, OpenAIServerError),
        (APIStatusError, 400, OpenAIAPIError),
    ],
)
def test_extract_maps_sdk_errors(
    sdk_error_type,
    status_code,
    expected_error,
):
    sdk_error = make_sdk_exception(
        sdk_error_type,
        status_code=status_code,
    )

    class MockResponses:
        def create(self, **kwargs):
            raise sdk_error

    class MockClient:
        responses = MockResponses()

    extractor = OpenAINutritionExtractor(
        model="gpt-test-model",
        client=MockClient(),
    )

    with pytest.raises(expected_error) as exc_info:
        extractor.extract(make_request())

    assert exc_info.value.__cause__ is sdk_error
