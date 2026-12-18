from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from diffbench.config import ModelProfile, ProviderProfile, RuntimeModel
from diffbench.providers.base import ModelRequest
from diffbench.schemas import ModelResponse


def runtime(alias: str) -> RuntimeModel:
    provider = ProviderProfile("test", "openai", "TEST_API_KEY")
    profile = ModelProfile(alias, "test", alias, "responses", "none")
    return RuntimeModel(profile, provider, "test-secret")


def make_dataset(root: Path) -> None:
    dataset = root / "dataset"
    (dataset / "images").mkdir(parents=True)
    (dataset / "golden").mkdir()
    rows = []
    for index in range(1, 4):
        reference = dataset / "images" / f"pair{index}_reference.png"
        candidate = dataset / "images" / f"pair{index}_candidate.png"
        Image.new("RGB", (12, 9), (255, 255, 255)).save(reference)
        Image.new("RGB", (12, 9), (255 - index, 10 * index, 20)).save(candidate)
        rows.append(
            {
                "pair_id": f"pair_{index}",
                "reference_image": f"images/{reference.name}",
                "candidate_image": f"images/{candidate.name}",
                "golden_differences_path": f"golden/pair{index}.json",
            }
        )
    gold1 = [
        {
            "difference_id": "g1",
            "difference": "The title is shifted and uses a different color.",
            "evaluation_dimensions": ["relation", "visual_properties"],
            "evaluation_dimension_reasoning": [
                {
                    "dimension": "relation",
                    "reasoning": "The title position and alignment differ.",
                    "subdimensions": ["position", "alignment"],
                },
                {
                    "dimension": "visual_properties",
                    "reasoning": "The title color differs.",
                    "subdimensions": ["color_and_appearance"],
                },
            ],
        },
        {
            "difference_id": "g2",
            "difference": "A text value is missing.",
            "evaluation_dimensions": ["content_integrity"],
            "evaluation_dimension_reasoning": [
                {
                    "dimension": "content_integrity",
                    "reasoning": "Text content is absent.",
                    "subdimensions": ["text_and_data"],
                }
            ],
        },
    ]
    gold2 = [
        {
            "difference_id": "g1",
            "difference": "The cards have a different gap.",
            "evaluation_dimensions": ["relation"],
            "evaluation_dimension_reasoning": [
                {
                    "dimension": "relation",
                    "reasoning": "The inter-card gap differs.",
                    "subdimensions": ["spacing"],
                }
            ],
        }
    ]
    for index, gold in enumerate((gold1, gold2, []), 1):
        (dataset / "golden" / f"pair{index}.json").write_text(
            json.dumps(gold), encoding="utf-8"
        )
    (dataset / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


class UnifiedFakeAdapter:
    def complete(self, request: ModelRequest) -> ModelResponse:
        prompt = request.prompt
        if prompt.startswith("Carefully compare"):
            payload = {
                "differences": [
                    {
                        "id": "d1",
                        "description": (
                            "In the reference image, the title is farther left. "
                            "In the candidate image, the title is shifted right."
                        ),
                    }
                ]
            }
        elif "PREDICTIONS\n" in prompt and "prediction_tags" in prompt:
            raw = prompt.split("PREDICTIONS\n", 1)[1].split("\n\nReturn a JSON", 1)[0]
            predictions = json.loads(raw)
            payload = {
                "prediction_tags": [
                    {
                        "prediction_id": item["prediction_id"],
                        "evaluation_dimension_reasoning": [
                            {
                                "dimension": "relation",
                                "reasoning": "The Prediction describes position.",
                                "subdimensions": ["position"],
                            }
                        ],
                    }
                    for item in predictions
                ]
            }
        elif "GOLDEN DIFFERENCES\n" in prompt:
            golden_text = prompt.split("GOLDEN DIFFERENCES\n", 1)[1].split(
                "\n\nPREDICTIONS", 1
            )[0]
            prediction_text = prompt.split("\n\nPREDICTIONS\n", 1)[1].split(
                "\n\nFor every Golden", 1
            )[0]
            golden = json.loads(golden_text)
            predictions = json.loads(prediction_text)
            ids = [item["prediction_id"] for item in predictions]
            payload = {
                "gold_evidence": [
                    {
                        "difference_id": item["difference_id"],
                        "support": "full" if ids else "none",
                        "same_target_error": False,
                        "support_prediction_ids": ids[:1],
                        "error_prediction_ids": [],
                        "reasoning": "The Prediction captures the Golden difference.",
                    }
                    for item in golden
                ],
                "unsupported_prediction_ids": [],
            }
        elif "RELEASED SUBDIMENSIONS\n" in prompt:
            children_text = prompt.split("RELEASED SUBDIMENSIONS\n", 1)[1].split(
                "\n\nFROZEN", 1
            )[0]
            children = json.loads(children_text)
            payload = {
                "subdimension_results": [
                    {
                        "subdimension": child,
                        "support": "full",
                        "same_target_error": False,
                        "reasoning": "Frozen evidence supports this child.",
                    }
                    for child in children
                ]
            }
        else:
            raise AssertionError("Unexpected fake-provider prompt")
        return ModelResponse(json.dumps(payload), {"input_tokens": 1, "output_tokens": 1})
