from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DetectionResponse(BaseModel):
    """One detected nutrition-label region."""

    model_config = ConfigDict(frozen=True)

    confidence: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str
    quadrilateral: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]


class ScanResponse(BaseModel):
    """Public response for a nutrition-label scan."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    status: Literal[
        "no_detection",
        "ambiguous_detection",
        "ocr_completed",
        "completed",
    ]
    image_id: str
    detections: list[DetectionResponse]
    ocr_input: dict[str, Any] | None = None
    extraction: dict[str, Any] | None = None
    extraction_provider: str | None = None
    extraction_model: str | None = None


class ComparisonRequest(BaseModel):
    """Product identity and extracted target nutrition for market comparison."""

    model_config = ConfigDict(frozen=True)

    product_name: str = Field(min_length=1, max_length=200)
    brand: str | None = Field(default=None, max_length=120)
    product_country: str | None = Field(default=None, max_length=80)
    countries: list[str] = Field(default_factory=list, max_length=50)
    extraction: dict[str, Any]


class ComparisonResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    product_name: str
    markets: list[str]
    alternatives: list[dict[str, Any]]
    result_count: int
    warnings: list[str] = Field(default_factory=list)
