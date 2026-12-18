"""Validated in-memory schemas shared by all DiffBench stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .taxonomy import canonical_dimensions, canonical_subdimensions


@dataclass(frozen=True)
class DimensionAnnotation:
    dimension: str
    reasoning: str
    subdimensions: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> DimensionAnnotation:
        dimension = str(value.get("dimension", "")).strip()
        reasoning = str(value.get("reasoning", "")).strip()
        if not reasoning:
            raise ValueError(f"Missing reasoning for dimension {dimension!r}")
        raw_children = value.get("subdimensions")
        if not isinstance(raw_children, list):
            raise ValueError(f"subdimensions must be an array for {dimension!r}")
        children = canonical_subdimensions(
            dimension, [str(item).strip() for item in raw_children]
        )
        return cls(dimension=dimension, reasoning=reasoning, subdimensions=children)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "reasoning": self.reasoning,
            "subdimensions": list(self.subdimensions),
        }


@dataclass(frozen=True)
class GoldenDifference:
    difference_id: str
    difference: str
    evaluation_dimensions: tuple[str, ...]
    dimension_annotations: tuple[DimensionAnnotation, ...]

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> GoldenDifference:
        difference_id = str(value.get("difference_id", "")).strip()
        difference = str(value.get("difference", "")).strip()
        if not difference_id or not difference:
            raise ValueError("Golden difference requires difference_id and difference")
        raw_dimensions = value.get("evaluation_dimensions")
        raw_annotations = value.get("evaluation_dimension_reasoning")
        if not isinstance(raw_dimensions, list) or not raw_dimensions:
            raise ValueError(f"Golden {difference_id} has no evaluation_dimensions")
        if not isinstance(raw_annotations, list):
            raise ValueError(
                f"Golden {difference_id} has no evaluation_dimension_reasoning"
            )
        dimensions = canonical_dimensions(
            [str(item).strip() for item in raw_dimensions]
        )
        annotations = tuple(
            DimensionAnnotation.from_mapping(item) for item in raw_annotations
        )
        annotation_dimensions = tuple(item.dimension for item in annotations)
        if annotation_dimensions != dimensions:
            raise ValueError(
                f"Golden {difference_id} dimension and reasoning order disagree"
            )
        return cls(difference_id, difference, dimensions, annotations)

    def annotation_for(self, dimension: str) -> DimensionAnnotation:
        for annotation in self.dimension_annotations:
            if annotation.dimension == dimension:
                return annotation
        raise KeyError(dimension)

    def to_dict(self) -> dict[str, Any]:
        return {
            "difference_id": self.difference_id,
            "difference": self.difference,
            "evaluation_dimensions": list(self.evaluation_dimensions),
            "evaluation_dimension_reasoning": [
                item.to_dict() for item in self.dimension_annotations
            ],
        }


@dataclass(frozen=True)
class DatasetPair:
    pair_id: str
    reference_image: str
    candidate_image: str
    golden_differences_path: str
    runtime_reference_image: Path
    runtime_candidate_image: Path
    runtime_golden_path: Path
    golden_differences: tuple[GoldenDifference, ...]

    def public_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "reference_image": self.reference_image,
            "candidate_image": self.candidate_image,
            "golden_differences_path": self.golden_differences_path,
        }


@dataclass(frozen=True)
class Prediction:
    prediction_id: str
    difference: str

    def to_dict(self) -> dict[str, str]:
        return {
            "prediction_id": self.prediction_id,
            "difference": self.difference,
        }


@dataclass(frozen=True)
class ModelResponse:
    text: str
    usage: dict[str, int | float | str | None]
    finish_reason: str | None = None
