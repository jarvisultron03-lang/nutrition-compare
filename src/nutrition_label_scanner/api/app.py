import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from nutrition_label_scanner.api.routes.comparison import router as comparison_router
from nutrition_label_scanner.api.routes.health import router as health_router
from nutrition_label_scanner.api.routes.scan import router as scan_router
from nutrition_label_scanner.config.settings import Settings, get_settings


def create_app(
    settings: Settings | None = None,
    *,
    detector_factory: Callable[..., Any] | None = None,
    ocr_factory: Callable[..., Any] | None = None,
    openai_client_factory: Callable[..., Any] | None = None,
    gemini_client_factory: Callable[..., Any] | None = None,
    extractor_factory: Callable[..., Any] | None = None,
) -> FastAPI:
    """Create the FastAPI application with managed model lifecycles."""

    app_settings = settings if settings is not None else get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = app_settings
        app.state.detector = None
        app.state.ocr_engine = None
        app.state.extractor = None
        app.state.openai_client = None
        app.state.gemini_client = None
        app.state.open_food_facts_client = None
        app.state.inference_semaphore = asyncio.Semaphore(
            app_settings.max_concurrent_inference
        )

        openai_client = None
        gemini_client = None

        try:
            if detector_factory is None:
                from nutrition_label_scanner.detection.engine import (
                    YOLOOBBDetector,
                )

                detector_constructor = YOLOOBBDetector
            else:
                detector_constructor = detector_factory

            if ocr_factory is None:
                from nutrition_label_scanner.ocr.engine import PaddleOCREngine

                ocr_constructor = PaddleOCREngine
            else:
                ocr_constructor = ocr_factory

            app.state.detector = detector_constructor(
                weights_path=app_settings.yolo_weights_path,
                confidence_threshold=app_settings.yolo_confidence_threshold,
                image_size=app_settings.yolo_image_size,
                device=app_settings.yolo_device,
            )

            app.state.ocr_engine = ocr_constructor(
                use_doc_orientation_classify=(
                    app_settings.ocr_use_doc_orientation_classify
                ),
                use_doc_unwarping=app_settings.ocr_use_doc_unwarping,
                use_textline_orientation=(app_settings.ocr_use_textline_orientation),
            )

            # Gemini is preferred when configured.
            if app_settings.gemini_api_key is not None:
                if gemini_client_factory is None:
                    from google import genai

                    client_constructor = genai.Client
                else:
                    client_constructor = gemini_client_factory

                gemini_client = client_constructor(
                    api_key=app_settings.gemini_api_key.get_secret_value(),
                    http_options={"timeout": int(app_settings.gemini_timeout * 1000)},
                )

                if extractor_factory is None:
                    from nutrition_label_scanner.extraction.providers.gemini_provider import (
                        GeminiNutritionExtractor,
                    )

                    extractor_constructor = GeminiNutritionExtractor
                else:
                    extractor_constructor = extractor_factory

                app.state.gemini_client = gemini_client
                app.state.extractor = extractor_constructor(
                    client=gemini_client,
                    model=app_settings.gemini_model,
                )

            # Fall back to OpenAI when Gemini is not configured.
            elif (
                app_settings.openai_api_key is not None
                and app_settings.openai_model is not None
            ):
                api_key = app_settings.openai_api_key
                model = app_settings.openai_model

                if openai_client_factory is None:
                    from openai import OpenAI

                    client_constructor = OpenAI
                else:
                    client_constructor = openai_client_factory

                if extractor_factory is None:
                    from nutrition_label_scanner.extraction.providers.openai_provider import (
                        OpenAINutritionExtractor,
                    )

                    extractor_constructor = OpenAINutritionExtractor
                else:
                    extractor_constructor = extractor_factory

                openai_client = client_constructor(
                    api_key=api_key.get_secret_value(),
                    timeout=app_settings.openai_timeout,
                    max_retries=app_settings.openai_max_retries,
                )

                app.state.openai_client = openai_client
                app.state.extractor = extractor_constructor(
                    client=openai_client,
                    model=model,
                )

            from nutrition_label_scanner.comparison.open_food_facts import (
                OpenFoodFactsClient,
            )

            app.state.open_food_facts_client = OpenFoodFactsClient(
                timeout=app_settings.open_food_facts_timeout
            )

            yield

        finally:
            if gemini_client is not None:
                gemini_client.close()

            if openai_client is not None:
                openai_client.close()

    app = FastAPI(
        title=app_settings.app_name,
        debug=app_settings.debug,
        lifespan=lifespan,
    )

    app.include_router(health_router)
    app.include_router(scan_router)
    app.include_router(comparison_router)

    return app
