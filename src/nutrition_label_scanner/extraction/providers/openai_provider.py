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
from nutrition_label_scanner.extraction.schemas import (
    build_openai_schema,
    load_authoritative_schema,
)
from nutrition_label_scanner.extraction.validator import validate_extraction


class OpenAIExtractionError(RuntimeError):
    """Base exception for OpenAI extraction failures."""


class OpenAIRefusalError(OpenAIExtractionError):
    """Raised when the model refuses an extraction request."""


class OpenAIIncompleteResponseError(OpenAIExtractionError):
    """Raised when the model does not complete its response."""


class OpenAIResponseFailedError(OpenAIExtractionError):
    """Raised when the OpenAI API reports a failed response."""


class OpenAIResponseParsingError(OpenAIExtractionError):
    """Raised when the model response cannot be parsed as valid JSON."""


class OpenAIAPIError(OpenAIExtractionError):
    """Base class for errors returned by the OpenAI API."""


class OpenAINetworkError(OpenAIAPIError):
    """Raised when a network or timeout failure occurs."""


class OpenAIRateLimitError(OpenAIAPIError):
    """Raised when the API rate limit is exceeded."""


class OpenAIAuthenticationError(OpenAIAPIError):
    """Raised when API authentication fails."""


class OpenAIRequestError(OpenAIAPIError):
    """Raised when the API rejects the request."""


class OpenAIServerError(OpenAIAPIError):
    """Raised when the API encounters a server-side failure."""


class OpenAINutritionExtractor(NutritionExtractor):
    """OpenAI implementation of the nutrition extraction interface."""

    def __init__(
        self,
        model: str,
        client: Any | None = None,
        *,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string.")

        self.model = model.strip()

        if client is None:
            from openai import OpenAI

            client = OpenAI(
                timeout=timeout,
                max_retries=max_retries,
            )

        self.client = client

    def extract(
        self,
        request: ExtractionRequest,
    ) -> ExtractionResponse:
        """Extract and validate nutrition information using OpenAI."""

        if not isinstance(request, ExtractionRequest):
            raise TypeError("request must be an ExtractionRequest instance.")

        # Load the authoritative schema and verify its version.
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

        # Build provider-specific request components.
        system_prompt = get_system_prompt(request.prompt_version)
        user_message = build_user_message(request)
        provider_schema = build_openai_schema(authoritative_schema)

        # Import SDK exceptions lazily because OpenAI is an optional dependency.
        from openai import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            AuthenticationError,
            BadRequestError,
            RateLimitError,
        )

        # Request structured output from OpenAI.
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=system_prompt,
                input=user_message,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "nutrition_extraction",
                        "strict": True,
                        "schema": provider_schema,
                    }
                },
            )
        except APITimeoutError as exc:
            raise OpenAINetworkError("The OpenAI request timed out.") from exc
        except APIConnectionError as exc:
            raise OpenAINetworkError("Could not connect to the OpenAI API.") from exc
        except RateLimitError as exc:
            raise OpenAIRateLimitError(
                "The OpenAI API rate limit was exceeded."
            ) from exc
        except AuthenticationError as exc:
            raise OpenAIAuthenticationError(
                "OpenAI API authentication failed."
            ) from exc
        except BadRequestError as exc:
            raise OpenAIRequestError("The OpenAI API rejected the request.") from exc
        except APIStatusError as exc:
            if exc.status_code >= 500:
                raise OpenAIServerError(
                    f"OpenAI server error (HTTP {exc.status_code})."
                ) from exc

            raise OpenAIAPIError(f"OpenAI API error (HTTP {exc.status_code}).") from exc
        # Check for an explicit model refusal.
        for output_item in getattr(response, "output", []):
            for content_item in getattr(output_item, "content", []):
                if getattr(content_item, "type", None) == "refusal":
                    refusal = getattr(content_item, "refusal", None)
                    raise OpenAIRefusalError(
                        f"OpenAI refused the extraction: {refusal}"
                    )

        # Check whether the response completed successfully.
        status = getattr(response, "status", None)

        if status == "failed":
            error = getattr(response, "error", None)
            error_code = getattr(error, "code", None)
            error_message = getattr(error, "message", None)

            raise OpenAIResponseFailedError(
                f"OpenAI API reported a failed response. "
                f"Code: {error_code!r}. Message: {error_message!r}"
            )

        if status == "incomplete":
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", None)

            raise OpenAIIncompleteResponseError(
                f"OpenAI response was incomplete. Reason: {reason!r}"
            )

        if status != "completed":
            raise OpenAIExtractionError(
                f"Unexpected OpenAI response status: {status!r}"
            )

        # Retrieve and parse the structured JSON.
        output_text = getattr(response, "output_text", None)

        if not isinstance(output_text, str) or not output_text.strip():
            raise OpenAIResponseParsingError(
                "OpenAI returned no structured output text."
            )
        try:
            result = json.loads(output_text)
        except json.JSONDecodeError as exc:
            raise OpenAIResponseParsingError("OpenAI returned invalid JSON.") from exc

        # Validate against the original authoritative schema.
        validate_extraction(result)

        # Preserve usage metadata when supplied by the API.
        usage_data = getattr(response, "usage", None)

        usage = ModelUsage(
            input_tokens=getattr(usage_data, "input_tokens", None),
            output_tokens=getattr(usage_data, "output_tokens", None),
            total_tokens=getattr(usage_data, "total_tokens", None),
        )

        return ExtractionResponse(
            result=result,
            provider="openai",
            model=self.model,
            usage=usage,
            request_id=getattr(response, "id", None),
        )
