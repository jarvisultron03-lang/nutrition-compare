import json
from typing import Any

from nutrition_label_scanner.extraction.base import (
    ExtractionRequest,
    ExtractionResponse,
    ModelUsage,
    NutritionExtractor,
)
from nutrition_label_scanner.extraction.prompts import (
    build_user_message,
    get_system_prompt,
)
from nutrition_label_scanner.extraction.schemas import load_authoritative_schema
from nutrition_label_scanner.extraction.validator import validate_extraction


class GeminiExtractionError(RuntimeError):
    """Base exception for Gemini extraction failures."""


class GeminiResponseParsingError(GeminiExtractionError):
    """Raised when Gemini returns invalid or empty JSON."""


class GeminiIncompleteResponseError(GeminiExtractionError):
    """Raised when Gemini does not complete its response."""


class GeminiNutritionExtractor(NutritionExtractor):
    """Gemini implementation of the nutrition extraction interface."""

    def __init__(
        self,
        model: str,
        client: Any | None = None,
        *,
        api_key: str | None = None,
        timeout: float = 90.0,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")

        self.model = model.strip()

        if client is None:
            from google import genai

            client = genai.Client(
                api_key=api_key,
                http_options={"timeout": int(timeout * 1000)},
            )

        self.client = client

    def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractionResponse:
        """Extract and validate nutrition information using Gemini."""

        if not isinstance(request, ExtractionRequest):
            raise TypeError("request must be an ExtractionRequest instance.")

        authoritative_schema = load_authoritative_schema()

        schema_version = (
            authoritative_schema.get("properties", {})
            .get("schema_version", {})
            .get("const")
        )

        if request.schema_version != schema_version:
            raise ValueError(
                f"Unsupported schema version {request.schema_version!r}. "
                f"Supported version: {schema_version!r}"
            )

        system_prompt = get_system_prompt(request.prompt_version)
        user_message = build_user_message(request)

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=user_message,
                config={
                    "system_instruction": system_prompt,
                    "response_mime_type": "application/json",
                },
            )
        except Exception as exc:
            raise GeminiExtractionError("Gemini API request failed.") from exc

        candidates = getattr(response, "candidates", None) or []

        if candidates:
            finish_reason = getattr(candidates[0], "finish_reason", None)
            finish_reason = getattr(finish_reason, "name", finish_reason)

            if finish_reason in {"MAX_TOKENS", "FINISH_REASON_MAX_TOKENS"}:
                raise GeminiIncompleteResponseError(
                    "Gemini response reached the output token limit."
                )

        output_text = getattr(response, "text", None)

        if not isinstance(output_text, str) or not output_text.strip():
            raise GeminiResponseParsingError(
                "Gemini returned no structured output text."
            )

        try:
            result = json.loads(output_text)
        except json.JSONDecodeError as exc:
            raise GeminiResponseParsingError("Gemini returned invalid JSON.") from exc

        validate_extraction(result)

        usage_data = getattr(response, "usage_metadata", None)

        usage = ModelUsage(
            input_tokens=getattr(usage_data, "prompt_token_count", None),
            output_tokens=getattr(usage_data, "candidates_token_count", None),
            total_tokens=getattr(usage_data, "total_token_count", None),
        )

        return ExtractionResponse(
            result=result,
            provider="gemini",
            model=self.model,
            usage=usage,
            request_id=getattr(response, "response_id", None),
        )
