from __future__ import annotations

from diffbench.metrics import compute_strict_metrics
from diffbench.reporting import render_strict_report


def test_multilabel_units_and_zero_categories() -> None:
    mapping = [
        {
            "pair_id": "p",
            "prediction_model": "m",
            "primary_results": [
                {"difference_id": "g", "dimension": "relation", "status": "fully_clean"},
                {"difference_id": "g", "dimension": "visual_properties", "status": "not_mentioned"},
            ],
        }
    ]
    children = [
        {
            "pair_id": "p",
            "prediction_model": "m",
            "subdimension_results": [
                {
                    "difference_id": "g",
                    "dimension": "relation",
                    "subdimension": "position",
                    "status": "fully_clean",
                },
                {
                    "difference_id": "g",
                    "dimension": "relation",
                    "subdimension": "alignment",
                    "status": "fully_clean",
                },
                {
                    "difference_id": "g",
                    "dimension": "visual_properties",
                    "subdimension": "color_and_appearance",
                    "status": "not_mentioned",
                },
            ],
        }
    ]
    result = compute_strict_metrics(mapping, children)
    assert result["primary"]["micro"]["units"] == 2
    assert result["primary"]["micro"]["strict_accuracy"] == 0.5
    assert result["subdimensions"]["micro"]["units"] == 3
    assert result["subdimensions"]["micro"]["strict_accuracy"] == 2 / 3
    report = render_strict_report(result)
    assert "layout" in report and "—" in report
