from copy import deepcopy
from pathlib import Path

from nutrition_label_scanner.extraction.schemas import (
    build_openai_schema,
    load_authoritative_schema,
)


def test_packaged_schema_matches_repository_schema():
    project_root = Path(__file__).resolve().parents[2]

    repository_schema = project_root / "schemas" / "nutrition-extraction-v1.schema.json"

    packaged_schema = (
        project_root
        / "src"
        / "nutrition_label_scanner"
        / "extraction"
        / "nutrition-extraction-v1.schema.json"
    )

    assert repository_schema.read_bytes() == packaged_schema.read_bytes()


def test_provider_schema_removes_unsupported_keywords():
    authoritative = load_authoritative_schema()

    provider_schema = build_openai_schema(authoritative)

    unsupported_keywords = {
        "allOf",
        "if",
        "then",
        "else",
        "minLength",
        "maxLength",
        "uniqueItems",
    }

    def inspect(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert key not in unsupported_keywords
                inspect(value)

        elif isinstance(node, list):
            for item in node:
                inspect(item)

    inspect(provider_schema)


def test_const_is_converted_to_enum():
    authoritative = load_authoritative_schema()

    provider_schema = build_openai_schema(authoritative)

    assert provider_schema["properties"]["schema_version"]["enum"] == ["1.0.0"]


def test_provider_schema_preserves_required_structure():
    authoritative = load_authoritative_schema()

    provider_schema = build_openai_schema(authoritative)

    assert provider_schema["type"] == "object"

    assert provider_schema["required"] == [
        "schema_version",
        "document",
        "nutrients",
        "extraction",
    ]

    assert "nutrients" in provider_schema["properties"]


def test_original_schema_remains_unchanged():
    authoritative = load_authoritative_schema()
    original_copy = deepcopy(authoritative)

    build_openai_schema(authoritative)

    assert authoritative == original_copy


def test_conditional_nutrient_validation_is_removed():
    authoritative = load_authoritative_schema()

    provider_schema = build_openai_schema(authoritative)

    nutrient_schema = provider_schema["properties"]["nutrients"]["items"]

    assert "allOf" not in nutrient_schema

    assert nutrient_schema["properties"]["value"]["type"] == [
        "number",
        "null",
    ]


def test_load_authoritative_schema_returns_expected_schema():
    schema = load_authoritative_schema()

    assert schema["title"] == "Nutrition Extraction"
    assert schema["properties"]["schema_version"]["const"] == "1.0.0"


def test_loaded_schema_contains_required_sections():
    schema = load_authoritative_schema()

    assert set(schema["required"]) == {
        "schema_version",
        "document",
        "nutrients",
        "extraction",
    }


def test_schema_loader_returns_independent_objects():
    first = load_authoritative_schema()
    second = load_authoritative_schema()

    first["title"] = "Modified"

    assert second["title"] == "Nutrition Extraction"


def test_every_object_satisfies_strict_mode_requirements():
    authoritative = load_authoritative_schema()
    provider_schema = build_openai_schema(authoritative)

    def inspect(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False

                properties = node.get("properties", {})
                required = node.get("required", [])

                assert set(properties.keys()) == set(required)

            for value in node.values():
                inspect(value)

        elif isinstance(node, list):
            for item in node:
                inspect(item)

    inspect(provider_schema)


def test_provider_schema_preserves_supported_constraints():
    authoritative = load_authoritative_schema()
    provider_schema = build_openai_schema(authoritative)

    serving_count = provider_schema["properties"]["document"]["properties"][
        "serving_information"
    ]["properties"]["servings_per_package"]

    daily_value_percentage = provider_schema["properties"]["nutrients"]["items"][
        "properties"
    ]["daily_value"]["properties"]["percentage"]

    detection_id = provider_schema["properties"]["nutrients"]["items"]["properties"][
        "source_detection_ids"
    ]["items"]

    assert serving_count["minimum"] == 0
    assert daily_value_percentage["minimum"] == 0
    assert detection_id["minimum"] == 0
