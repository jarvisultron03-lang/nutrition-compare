from nutrition_label_scanner.comparison.nutrition import (
    compare_nutrients,
    normalize_off_nutrients,
    normalize_target_nutrients,
)


def test_normalizes_kilojoules_and_milligrams_without_losing_basis():
    result = normalize_target_nutrients(
        {
            "nutrients": [
                {
                    "normalized_name": "energy",
                    "original_name": "Energy",
                    "value": 418.4,
                    "unit": "kJ",
                    "basis": {"type": "per_100g"},
                    "status": "extracted",
                },
                {
                    "normalized_name": "salt",
                    "original_name": "Salt",
                    "value": 500,
                    "unit": "mg",
                    "basis": {"type": "per_100g"},
                    "status": "extracted",
                },
            ]
        }
    )
    assert abs(result["energy"]["value"] - 100) < 1e-9
    assert result["salt"]["value"] == 0.5
    assert result["salt"]["basis"] == "per_100g"


def test_missing_open_food_facts_values_remain_none():
    result = normalize_off_nutrients({"fat_100g": 2.5})
    assert result["fat"] == 2.5
    assert result["sugars"] is None


def test_differences_are_not_calculated_for_missing_or_zero_target_values():
    target = {
        "fat": {"value": 2.0, "unit": "g", "basis": "per_100g"},
        "sugar": {"value": 0.0, "unit": "g", "basis": "per_100g"},
        "protein": {"value": None, "unit": "g", "basis": "per_100g"},
    }
    result = compare_nutrients(target, {"fat": 3.0, "sugar": 1.0, "protein": 4.0})
    assert result["fat"]["absolute_difference"] == 1.0
    assert result["fat"]["percentage_difference"] == 50.0
    assert result["sugar"]["percentage_difference"] is None
    assert result["protein"]["available"] is False
