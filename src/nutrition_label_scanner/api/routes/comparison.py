"""European-market product comparison endpoint."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from nutrition_label_scanner.api.dependencies import get_settings
from nutrition_label_scanner.api.models.scan import (
    ComparisonRequest,
    ComparisonResponse,
)
from nutrition_label_scanner.comparison.nutrition import normalize_target_nutrients
from nutrition_label_scanner.comparison.open_food_facts import (
    EUROPEAN_COUNTRIES,
    OpenFoodFactsError,
    rank_alternatives,
)
from nutrition_label_scanner.config.settings import Settings

router = APIRouter(prefix="/api/v1", tags=["comparison"])


@router.post("/compare", response_model=ComparisonResponse)
async def compare_product(
    payload: ComparisonRequest,
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ComparisonResponse:
    """Find nutritionally comparable products in selected European markets.

    This endpoint performs a live, read-only Open Food Facts request only when
    NLS_OPEN_FOOD_FACTS_ENABLED=true. It is disabled by default.
    """
    if not settings.open_food_facts_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Open Food Facts search is disabled. Enable it explicitly in configuration.",
        )
    invalid = set(payload.countries) - set(EUROPEAN_COUNTRIES)
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unsupported country codes: {sorted(invalid)}",
        )
    if not payload.extraction.get("nutrients"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="The extraction contains no nutrient records to compare.",
        )
    client: Any = getattr(request.app.state, "open_food_facts_client", None)
    if client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Open Food Facts client is unavailable.",
        )
    target_nutrients = normalize_target_nutrients(payload.extraction)
    if not target_nutrients:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No supported nutrients were found in the extraction.",
        )
    try:
        products = await run_in_threadpool(
            client.search,
            payload.product_name,
            payload.countries,
            brand=payload.brand,
            page_size=15,
        )
    except OpenFoodFactsError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not retrieve products from Open Food Facts.",
        ) from exc
    alternatives = rank_alternatives(
        payload.product_name,
        payload.brand,
        products,
        target_nutrients,
    )
    markets = payload.countries or list(EUROPEAN_COUNTRIES)
    warnings = []
    if not alternatives:
        warnings.append(
            "No comparable products with sufficient name similarity were found."
        )
    if any(item.get("basis") == "per_100ml" for item in target_nutrients.values()):
        warnings.append(
            "Per-100ml target values are not compared with Open Food Facts per-100g values."
        )
    return ComparisonResponse(
        product_name=payload.product_name,
        markets=markets,
        alternatives=alternatives,
        result_count=len(alternatives),
        warnings=warnings,
    )
