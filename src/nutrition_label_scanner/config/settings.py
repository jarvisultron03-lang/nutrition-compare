from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="NLS_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Nutrition Label Scanner"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False

    # YOLO detection
    yolo_weights_path: Path = Path(
        "data/nutrition_label_cv_experiment/runs/fold4_80/weights/best.pt"
    )
    yolo_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    yolo_image_size: int = Field(default=640, gt=0)
    yolo_device: str = "cpu"

    # PaddleOCR — preserve tested production settings
    ocr_use_doc_orientation_classify: bool = True
    ocr_use_doc_unwarping: bool = False
    ocr_use_textline_orientation: bool = True

    # OpenAI — optional
    openai_api_key: SecretStr | None = None
    openai_model: str | None = None
    openai_timeout: float = Field(default=60.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0)

    # Gemini — optional
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout: float = Field(default=90.0, gt=0)

    # Open Food Facts — live requests are opt-in and disabled by default
    open_food_facts_enabled: bool = False
    open_food_facts_timeout: float = Field(default=15.0, gt=0)

    # Request artifacts
    artifacts_dir: Path = Path("artifacts")

    # Upload validation
    upload_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    allowed_image_extensions: list[str] = Field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".webp"]
    )

    # Inference resource limits
    max_concurrent_inference: int = Field(default=1, gt=0)

    @field_validator("allowed_image_extensions", mode="before")
    @classmethod
    def normalize_image_extensions(cls, value: list[str]) -> list[str]:
        """Normalize and validate supported image file extensions."""

        supported_extensions = {".jpg", ".jpeg", ".png", ".webp"}

        if not isinstance(value, list) or not value:
            raise ValueError("At least one allowed image extension is required.")

        normalized = []

        for extension in value:
            if not isinstance(extension, str) or not extension.strip():
                raise ValueError("Image extensions must be non-empty strings.")

            extension = extension.strip().lower()

            if not extension.startswith("."):
                extension = f".{extension}"

            if extension not in supported_extensions:
                raise ValueError(f"Unsupported image extension: {extension}")

            if extension in normalized:
                raise ValueError(f"Duplicate image extension: {extension}")

            normalized.append(extension)

        return normalized

    @model_validator(mode="after")
    def validate_openai_configuration(self) -> "Settings":

        if (
            self.openai_api_key is not None
            and not self.openai_api_key.get_secret_value().strip()
        ):
            raise ValueError("NLS_OPENAI_API_KEY cannot be empty.")

        if self.openai_api_key and not self.openai_model:
            raise ValueError(
                "NLS_OPENAI_MODEL must be set when NLS_OPENAI_API_KEY is configured."
            )

        if self.openai_model is not None and not self.openai_model.strip():
            raise ValueError("NLS_OPENAI_MODEL cannot be empty.")

        if (
            self.gemini_api_key is not None
            and not self.gemini_api_key.get_secret_value().strip()
        ):
            raise ValueError("NLS_GEMINI_API_KEY cannot be empty.")

        if not self.gemini_model.strip():
            raise ValueError("NLS_GEMINI_MODEL cannot be empty.")

        if self.environment == "production" and self.debug:
            raise ValueError("NLS_DEBUG must be false in production.")

        return self

    @property
    def extraction_available(self) -> bool:
        """Whether at least one extraction provider is configured."""
        openai_available = (
            self.openai_api_key is not None and self.openai_model is not None
        )
        gemini_available = self.gemini_api_key is not None

        return openai_available or gemini_available


def get_settings() -> Settings:
    """Create application settings."""
    return Settings()
