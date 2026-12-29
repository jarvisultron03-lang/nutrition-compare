"""Normalize extracted and Open Food Facts nutrition values for comparison."""

from __future__ import annotations

from typing import Any

NUTRIENT_FIELDS: dict[str, tuple[str, str]] = {
    "energy": ("energy-kcal_100g", "kcal"),
    "fat": ("fat_100g", "g"),
    "saturated_fat": ("saturated-fat_100g", "g"),
    "carbohydrates": ("carbohydrates_100g", "g"),
    "sugars": ("sugars_100g", "g"),
    "fiber": ("fiber_100g", "g"),
    "protein": ("proteins_100g", "g"),
    "salt": ("salt_100g", "g"),
}

ALIASES = {
    "energy": "energy",
    "energy_kcal": "energy",
    "calories": "energy",
    "fat": "fat",
    "total_fat": "fat",
    "saturated_fat": "saturated_fat",
    "saturates": "saturated_fat",
    "carbohydrates": "carbohydrates",
    "carbs": "carbohydrates",
    "sugars": "sugars",
    "sugar": "sugars",
    "fiber": "fiber",
    "fibre": "fiber",
    "protein": "protein",
    "proteins": "protein",
    "salt": "salt",
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value >= 0 else None


def normalize_target_nutrients(extraction: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return known nutrients in a common per-100g/per-100ml representation.

    Unknown nutrients, ambiguous values, and non-standard units are preserved as
    unavailable rather than guessed or converted.
    """
    normalized: dict[str, dict[str, Any]] = {}
    for item in extraction.get("nutrients", []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("normalized_name") or item.get("original_name") or "")
        key = ALIASES.get(name.strip().lower().replace(" ", "_").replace("-", "_"))
        if key is None:
            continue
        basis = item.get("basis") or {}
        basis_type = basis.get("type")
        unit = (item.get("unit") or "").strip().lower()
        value = (
            _number(item.get("value")) if item.get("status") == "extracted" else None
        )
        expected_unit = NUTRIENT_FIELDS[key][1]
        if value is not None and key == "energy":
            if unit in {"kj", "kilojoule", "kilojoules"}:
                value /= 4.184
                unit = "kcal"
            elif unit in {"kcal", "cal", "kcalories"}:
                unit = "kcal"
            else:
                value = None
        elif value is not None and expected_unit == "g":
            if unit in {"mg", "milligram", "milligrams"}:
                value /= 1000
                unit = "g"
            elif unit in {"g", "gram", "grams"}:
                unit = "g"
            else:
                value = None
        if basis_type not in {"per_100g", "per_100ml"}:
            value = None
        normalized[key] = {
            "value": value,
            "unit": expected_unit,
            "basis": basis_type,
            "status": item.get("status", "unreadable")
            if value is not None
            else item.get("status", "unavailable"),
            "original_name": item.get("original_name"),
        }
    return normalized


def normalize_off_nutrients(
    nutriments: dict[str, Any], basis: str = "per_100g"
) -> dict[str, float | None]:
    """Read Open Food Facts values without replacing missing data with zero."""
    if basis != "per_100g":
        return {name: None for name in NUTRIENT_FIELDS}
    result: dict[str, float | None] = {}
    for name, (field, _unit) in NUTRIENT_FIELDS.items():
        result[name] = _number(nutriments.get(field))
    # OFF often provides energy only in kJ; convert only when kcal is absent.
    if result["energy"] is None:
        kj = _number(nutriments.get("energy-kj_100g"))
        result["energy"] = kj / 4.184 if kj is not None else None
    return result


def compare_nutrients(
    target: dict[str, dict[str, Any]], alternative: dict[str, float | None]
) -> dict[str, dict[str, Any]]:
    """Calculate signed absolute and percentage differences where meaningful."""
    comparisons: dict[str, dict[str, Any]] = {}
    for name, target_item in target.items():
        target_value = target_item.get("value")
        alternative_value = alternative.get(name)
        comparable = (
            target_item.get("basis") == "per_100g"
            and target_value is not None
            and alternative_value is not None
        )
        difference = alternative_value - target_value if comparable else None
        percentage = (
            difference / target_value * 100
            if comparable and target_value != 0
            else None
        )
        comparisons[name] = {
            "target_value": target_value,
            "alternative_value": alternative_value,
            "unit": target_item.get("unit"),
            "basis": target_item.get("basis"),
            "absolute_difference": difference,
            "percentage_difference": percentage,
            "available": comparable,
        }
    return comparisons
