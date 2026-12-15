from typing import Any

from jsonschema import Draft202012Validator

from nutrition_label_scanner.extraction.schemas import (
    load_authoritative_schema,
)


class ExtractionValidationError(ValueError):
    """Raised when an LLM extraction fails authoritative validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)

        message = "Extraction validation failed:\n"
        message += "\n".join(f"- {error}" for error in errors)

        super().__init__(message)


def validate_extraction(result: Any) -> dict[str, Any]:
    """Validate an extraction against the authoritative JSON Schema.

    Returns the original result unchanged when valid.
    Raises ExtractionValidationError when invalid.
    """

    schema = load_authoritative_schema()
    validator = Draft202012Validator(schema)

    validation_errors = sorted(
        validator.iter_errors(result),
        key=lambda error: error.json_path,
    )

    if validation_errors:
        messages = [
            f"{error.json_path}: {error.message}" for error in validation_errors
        ]

        raise ExtractionValidationError(messages)

    return result
