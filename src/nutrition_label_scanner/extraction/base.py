from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtractionRequest:
    """Input supplied to a nutrition extraction provider."""

    ocr_input: dict[str, Any]
    prompt_version: str = "1.0.0"
    schema_version: str = "1.0.0"


@dataclass(frozen=True)
class ModelUsage:
    """Token usage reported by the provider."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ExtractionResponse:
    """Provider-independent response from a language model."""

    result: dict[str, Any]
    provider: str
    model: str
    usage: ModelUsage = field(default_factory=ModelUsage)
    request_id: str | None = None


class NutritionExtractor(ABC):
    """Common interface implemented by all LLM providers."""

    @abstractmethod
    def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractionResponse:
        """Extract structured nutrition information from OCR input."""
        raise NotImplementedError
