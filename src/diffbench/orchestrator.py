"""Import-based end-to-end DiffBench orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import RuntimeModel
from .mapping import MappingConfig, map_predictions_to_golden
from .metrics import load_and_compute_strict_metrics
from .prediction import PredictionRunConfig, generate_predictions
from .prediction_tagging import PredictionTaggingConfig, tag_predictions
from .providers import ModelAdapter
from .reporting import write_strict_report
from .schemas import DatasetPair
from .subdimension_evaluation import (
    SubdimensionEvaluationConfig,
    evaluate_subdimensions,
)


@dataclass(frozen=True)
class PipelineConfig:
    pairs: tuple[DatasetPair, ...]
    prediction_models: tuple[RuntimeModel, ...]
    evaluator_model: RuntimeModel
    tagger_model: RuntimeModel
    output_dir: Path
    workers: int = 1
    batch_size: int = 10
    max_output_tokens: int = 32768
    image_max_bytes: int = 2_000_000
    timeout: float = 600.0
    attempts: int = 3
    resume: bool = False
    working_directory: Path | None = None
    adapter_factories: dict[str, Callable[[], ModelAdapter]] | None = None


def _factory(
    config: PipelineConfig, alias: str
) -> Callable[[], ModelAdapter] | None:
    if config.adapter_factories is None:
        return None
    return config.adapter_factories.get(alias)


def run_pipeline(config: PipelineConfig) -> list[dict[str, Path]]:
    artifacts: list[dict[str, Path]] = []
    for prediction_model in config.prediction_models:
        prediction_path = generate_predictions(
            PredictionRunConfig(
                pairs=config.pairs,
                runtime_model=prediction_model,
                output_dir=config.output_dir,
                workers=config.workers,
                max_output_tokens=config.max_output_tokens,
                image_max_bytes=config.image_max_bytes,
                timeout=config.timeout,
                attempts=config.attempts,
                resume=config.resume,
                working_directory=config.working_directory,
                adapter_factory=_factory(config, prediction_model.profile.alias),
            )
        )
        tag_path = tag_predictions(
            PredictionTaggingConfig(
                prediction_path=prediction_path.relative_to(
                    (config.working_directory or Path.cwd()).resolve()
                ),
                runtime_model=config.tagger_model,
                output_dir=config.output_dir,
                workers=config.workers,
                max_output_tokens=config.max_output_tokens,
                timeout=config.timeout,
                attempts=config.attempts,
                resume=config.resume,
                working_directory=config.working_directory,
                adapter_factory=_factory(config, config.tagger_model.profile.alias),
            )
        )
        mapping_path = map_predictions_to_golden(
            MappingConfig(
                pairs=config.pairs,
                prediction_path=prediction_path.relative_to(
                    (config.working_directory or Path.cwd()).resolve()
                ),
                tag_path=tag_path.relative_to(
                    (config.working_directory or Path.cwd()).resolve()
                ),
                runtime_model=config.evaluator_model,
                output_dir=config.output_dir,
                workers=config.workers,
                batch_size=config.batch_size,
                max_output_tokens=config.max_output_tokens,
                timeout=config.timeout,
                attempts=config.attempts,
                resume=config.resume,
                working_directory=config.working_directory,
                adapter_factory=_factory(config, config.evaluator_model.profile.alias),
            )
        )
        subdimension_path = evaluate_subdimensions(
            SubdimensionEvaluationConfig(
                pairs=config.pairs,
                prediction_path=prediction_path.relative_to(
                    (config.working_directory or Path.cwd()).resolve()
                ),
                mapping_path=mapping_path.relative_to(
                    (config.working_directory or Path.cwd()).resolve()
                ),
                runtime_model=config.evaluator_model,
                output_dir=config.output_dir,
                workers=config.workers,
                max_output_tokens=config.max_output_tokens,
                timeout=config.timeout,
                attempts=config.attempts,
                resume=config.resume,
                working_directory=config.working_directory,
                adapter_factory=_factory(config, config.evaluator_model.profile.alias),
            )
        )
        cwd = (config.working_directory or Path.cwd()).resolve()
        metrics = load_and_compute_strict_metrics(
            mapping_path.relative_to(cwd),
            subdimension_path.relative_to(cwd),
            working_directory=config.working_directory,
        )
        result_json, result_markdown, _ = write_strict_report(
            metrics,
            config.output_dir,
            resume=config.resume,
            working_directory=config.working_directory,
        )
        artifacts.append(
            {
                "predictions": prediction_path,
                "prediction_tags": tag_path,
                "mapping": mapping_path,
                "subdimensions": subdimension_path,
                "strict_json": result_json,
                "strict_markdown": result_markdown,
            }
        )
    return artifacts
