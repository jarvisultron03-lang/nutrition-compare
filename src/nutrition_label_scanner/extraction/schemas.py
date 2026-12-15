import json
from copy import deepcopy
from importlib.resources import files
from typing import Any

SCHEMA_RESOURCE = "nutrition-extraction-v1.schema.json"


def load_authoritative_schema() -> dict[str, Any]:
    """Load the authoritative nutrition extraction schema."""

    schema_resource = files("nutrition_label_scanner.extraction").joinpath(
        SCHEMA_RESOURCE
    )

    with schema_resource.open("r", encoding="utf-8") as file:
        return json.load(file)


UNSUPPORTED_SCHEMA_KEYWORDS = {
    "allOf",
    "if",
    "then",
    "else",
    "minLength",
    "maxLength",
    "uniqueItems",
}


def build_openai_schema(
    authoritative_schema: dict[str, Any],
) -> dict[str, Any]:
    """Build a schema compatible with OpenAI Structured Outputs.

    The authoritative schema remains unchanged and is used
    for strict validation after the LLM response.
    """

    def simplify(node: Any) -> Any:

        if isinstance(node, dict):
            simplified = {}

            for key, value in node.items():
                if key in UNSUPPORTED_SCHEMA_KEYWORDS:
                    continue

                if key == "const":
                    simplified["enum"] = [value]
                    continue

                simplified[key] = simplify(value)

            return simplified

        if isinstance(node, list):
            return [simplify(item) for item in node]

        return node

    return simplify(deepcopy(authoritative_schema))
