import os

import pytest
from pydantic import ValidationError

from nutrition_label_scanner.config.settings import Settings


@pytest.fixture(autouse=True)
def clear_settings_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("NLS_"):
            monkeypatch.delenv(name)


def create_settings() -> Settings:
    return Settings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_default_settings():
    settings = create_settings()

    assert settings.app_name == "Nutrition Label Scanner"
    assert settings.environment == "development"
    assert settings.debug is False
    assert settings.yolo_device == "cpu"
    assert settings.yolo_confidence_threshold == 0.25
    assert settings.ocr_use_doc_orientation_classify is True
    assert settings.ocr_use_doc_unwarping is False
    assert settings.ocr_use_textline_orientation is True
    assert settings.extraction_available is False


def test_settings_load_environment_variables(monkeypatch):
    monkeypatch.setenv("NLS_ENVIRONMENT", "test")
    monkeypatch.setenv("NLS_DEBUG", "true")
    monkeypatch.setenv("NLS_YOLO_DEVICE", "cuda:0")
    monkeypatch.setenv("NLS_YOLO_CONFIDENCE_THRESHOLD", "0.4")
    monkeypatch.setenv("NLS_OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("NLS_OPENAI_MODEL", "test-model")

    settings = create_settings()

    assert settings.environment == "test"
    assert settings.debug is True
    assert settings.yolo_device == "cuda:0"
    assert settings.yolo_confidence_threshold == 0.4
    assert settings.openai_api_key is not None
    assert settings.extraction_available is True


@pytest.mark.parametrize(
    "environment",
    [
        {"NLS_OPENAI_API_KEY": "test-key-not-real"},
        {
            "NLS_OPENAI_API_KEY": "   ",
            "NLS_OPENAI_MODEL": "test-model",
        },
        {
            "NLS_OPENAI_API_KEY": "test-key-not-real",
            "NLS_OPENAI_MODEL": "   ",
        },
    ],
    ids=[
        "missing-model",
        "empty-api-key",
        "empty-model",
    ],
)
def test_invalid_openai_configuration_is_rejected(monkeypatch, environment):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        create_settings()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("NLS_YOLO_CONFIDENCE_THRESHOLD", "1.1"),
        ("NLS_YOLO_IMAGE_SIZE", "0"),
        ("NLS_UPLOAD_MAX_BYTES", "0"),
        ("NLS_MAX_CONCURRENT_INFERENCE", "0"),
    ],
)
def test_invalid_numeric_settings_are_rejected(monkeypatch, field, value):
    monkeypatch.setenv(field, value)

    with pytest.raises(ValidationError):
        create_settings()


@pytest.mark.parametrize(
    ("extensions", "expected"),
    [
        ([".JPG", ".PNG"], [".jpg", ".png"]),
        (["jpg", "png"], [".jpg", ".png"]),
        ([" .JPEG ", " WebP "], [".jpeg", ".webp"]),
    ],
)
def test_image_extensions_are_normalized(extensions, expected):
    settings = Settings(
        _env_file=None,
        allowed_image_extensions=extensions,
    )

    assert settings.allowed_image_extensions == expected


@pytest.mark.parametrize(
    "extensions",
    [
        [],
        [""],
        ["   "],
        ["bmp"],
        [".gif"],
        [".JPG", "jpg"],
        None,
    ],
)
def test_invalid_image_extensions_are_rejected(extensions):
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            allowed_image_extensions=extensions,
        )


def test_debug_mode_is_rejected_in_production(monkeypatch):
    monkeypatch.setenv("NLS_ENVIRONMENT", "production")
    monkeypatch.setenv("NLS_DEBUG", "true")

    with pytest.raises(ValidationError, match="NLS_DEBUG must be false"):
        create_settings()


def test_gemini_settings_defaults():
    settings = create_settings()

    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_timeout == 90.0
    assert settings.extraction_available is False


def test_gemini_configuration_enables_extraction(monkeypatch):
    monkeypatch.setenv("NLS_GEMINI_API_KEY", "fake-gemini-test-key")

    settings = create_settings()

    assert settings.gemini_api_key is not None
    assert settings.extraction_available is True


@pytest.mark.parametrize(
    ("environment", "error_message"),
    [
        (
            {"NLS_GEMINI_API_KEY": "   "},
            "NLS_GEMINI_API_KEY cannot be empty",
        ),
        (
            {
                "NLS_GEMINI_API_KEY": "fake-test-key",
                "NLS_GEMINI_MODEL": "   ",
            },
            "NLS_GEMINI_MODEL cannot be empty",
        ),
    ],
    ids=["empty-api-key", "empty-model"],
)
def test_invalid_gemini_configuration_is_rejected(
    monkeypatch, environment, error_message
):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=error_message):
        create_settings()
