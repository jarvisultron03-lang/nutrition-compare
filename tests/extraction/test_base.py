import pytest

from nutrition_label_scanner.extraction.base import (
    ExtractionRequest,
    ExtractionResponse,
    ModelUsage,
    NutritionExtractor,
)


class DummyExtractor(NutritionExtractor):
    """A fake provider used only for interface testing."""

    def extract(self, request: ExtractionRequest) -> ExtractionResponse:
        return ExtractionResponse(
            result={"nutrients": []},
            provider="dummy",
            model="dummy-model",
            usage=ModelUsage(
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
            ),
        )


def test_concrete_extractor_implements_interface():
    extractor = DummyExtractor()

    request = ExtractionRequest(ocr_input={"document": {}, "ocr": {}})

    response = extractor.extract(request)

    assert isinstance(response, ExtractionResponse)
    assert response.provider == "dummy"
    assert response.model == "dummy-model"
    assert response.result == {"nutrients": []}


def test_usage_metadata_is_preserved():
    extractor = DummyExtractor()

    response = extractor.extract(ExtractionRequest(ocr_input={}))

    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 50
    assert response.usage.total_tokens == 150


def test_incomplete_extractor_cannot_be_instantiated():
    class IncompleteExtractor(NutritionExtractor):
        pass

    with pytest.raises(TypeError):
        IncompleteExtractor()


def test_extraction_request_preserves_version_information():
    request = ExtractionRequest(
        ocr_input={"document": {}, "ocr": {}},
        prompt_version="1.1.0",
        schema_version="1.0.0",
    )

    assert request.prompt_version == "1.1.0"
    assert request.schema_version == "1.0.0"
