import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from nutrition_label_scanner.detection.engine import Detection
from nutrition_label_scanner.extraction.base import (
    ExtractionRequest,
    ExtractionResponse,
)
from nutrition_label_scanner.ocr.formatter import build_ocr_input

PipelineStatus = Literal[
    "no_detection",
    "ambiguous_detection",
    "ocr_completed",
    "completed",
]


@dataclass(frozen=True)
class PipelineResult:
    """Result of processing one packaged-food image."""

    status: PipelineStatus
    image_id: str
    detections: tuple[Detection, ...]
    crop_path: Path | None = None
    ocr_input_path: Path | None = None
    extraction_path: Path | None = None
    extraction_response: ExtractionResponse | None = None


class PipelineError(RuntimeError):
    """Base exception for nutrition-label pipeline failures."""


class ImageReadError(PipelineError):
    """Raised when the source image cannot be read."""


class ArtifactExistsError(PipelineError):
    """Raised when processing would overwrite an existing artifact."""


class AmbiguousDetectionError(PipelineError):
    """Raised when more than one nutrition-label candidate is detected."""


class NutritionLabelPipeline:
    """Orchestrate nutrition-label detection, OCR, and extraction."""

    def __init__(
        self,
        detector,
        ocr_engine,
        extractor,
        *,
        output_dir: str | Path = "ocr_output",
    ) -> None:
        self.detector = detector
        self.ocr_engine = ocr_engine
        self.extractor = extractor
        self.output_dir = Path(output_dir)

    def process(self, image_path: str | Path) -> PipelineResult:
        """Process one packaged-food image through detection and OCR."""

        import cv2

        from nutrition_label_scanner.imaging.perspective import (
            perspective_crop,
        )

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(f"Input image not found: {image_path}")

        image_id = image_path.stem
        image = cv2.imread(str(image_path))

        if image is None:
            raise ImageReadError(f"Could not read input image: {image_path}")

        detections = tuple(self.detector.predict(image_path))

        if not detections:
            return PipelineResult(
                status="no_detection",
                image_id=image_id,
                detections=(),
            )

        if len(detections) > 1:
            return PipelineResult(
                status="ambiguous_detection",
                image_id=image_id,
                detections=detections,
            )

        crop_path = self.output_dir / f"{image_id}_nutrition_crop.jpg"
        ocr_input_path = self.output_dir / f"{image_id}_ocr_input_v1.json"

        extraction_path = self.output_dir / f"{image_id}_extraction_v1.json"

        for artifact_path in (crop_path, ocr_input_path, extraction_path):
            if artifact_path.exists():
                raise ArtifactExistsError(f"Artifact already exists: {artifact_path}")

        detection = detections[0]
        crop = perspective_crop(image, detection.quadrilateral)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(str(crop_path), crop):
            raise PipelineError(
                f"Could not save perspective-corrected crop: {crop_path}"
            )

        ocr_inference = self.ocr_engine.predict(crop_path)

        ocr_input = build_ocr_input(
            ocr_inference.result,
            image_id=image_id,
            crop_width=int(crop.shape[1]),
            crop_height=int(crop.shape[0]),
            orientation_transform="perspective_correction",
            document_orientation_angle=(ocr_inference.document_orientation_angle),
            detection_model=self.ocr_engine.detection_model,
            recognition_model=self.ocr_engine.recognition_model,
            engine_version=self.ocr_engine.engine_version,
            model_settings=self.ocr_engine.model_settings,
        )

        try:
            with ocr_input_path.open("x", encoding="utf-8") as file:
                json.dump(
                    ocr_input,
                    file,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
        except FileExistsError as exc:
            raise ArtifactExistsError(
                f"Artifact already exists: {ocr_input_path}"
            ) from exc

        if self.extractor is None:
            return PipelineResult(
                status="ocr_completed",
                image_id=image_id,
                detections=detections,
                crop_path=crop_path,
                ocr_input_path=ocr_input_path,
            )

        extraction_response = self.extractor.extract(
            ExtractionRequest(ocr_input=ocr_input)
        )
        try:
            with extraction_path.open("x", encoding="utf-8") as file:
                json.dump(
                    extraction_response.result,
                    file,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
        except FileExistsError as exc:
            raise ArtifactExistsError(
                f"Artifact already exists: {extraction_path}"
            ) from exc

        return PipelineResult(
            status="completed",
            image_id=image_id,
            detections=detections,
            crop_path=crop_path,
            ocr_input_path=ocr_input_path,
            extraction_path=extraction_path,
            extraction_response=extraction_response,
        )
