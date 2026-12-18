"""DiffBench command-line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import (
    load_provider_configuration,
    resolve_runtime_model,
)
from .dataset import load_dataset
from .mapping import MappingConfig, map_predictions_to_golden
from .metrics import load_and_compute_strict_metrics
from .orchestrator import PipelineConfig, run_pipeline
from .prediction import PredictionRunConfig, generate_predictions
from .prediction_tagging import PredictionTaggingConfig, tag_predictions
from .redaction import redact_text
from .reporting import write_strict_report
from .subdimension_evaluation import (
    SubdimensionEvaluationConfig,
    evaluate_subdimensions,
)

DEFAULT_EVALUATOR = "gpt-5.6-sol"


def _dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--manifest", type=Path, default=Path("manifest.jsonl"))


def _runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider-config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-output-tokens", type=int, default=32768)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--resume", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diffbench",
        description="Generate and strictly evaluate visual-difference Predictions.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser("predict", help="Generate visual-difference Predictions")
    _dataset_arguments(predict)
    _runtime_arguments(predict)
    predict.add_argument("--models", nargs="+", required=True)
    predict.add_argument("--image-max-bytes", type=int, default=2_000_000)

    tag = commands.add_parser("tag", help="Tag Predictions with dimensions and subdimensions")
    _runtime_arguments(tag)
    tag.add_argument("--predictions", type=Path, required=True)
    tag.add_argument("--tagger-model", default=DEFAULT_EVALUATOR)

    mapping = commands.add_parser("map", help="Map tagged Predictions to Golden differences")
    _dataset_arguments(mapping)
    _runtime_arguments(mapping)
    mapping.add_argument("--predictions", type=Path, required=True)
    mapping.add_argument("--prediction-tags", type=Path, required=True)
    mapping.add_argument("--evaluator-model", default=DEFAULT_EVALUATOR)
    mapping.add_argument("--batch-size", type=int, default=10)

    evaluate = commands.add_parser(
        "evaluate", help="Evaluate subdimensions and report strict accuracy"
    )
    _dataset_arguments(evaluate)
    _runtime_arguments(evaluate)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--mapping", type=Path, required=True)
    evaluate.add_argument("--evaluator-model", default=DEFAULT_EVALUATOR)

    run = commands.add_parser("run", help="Run the complete DiffBench pipeline")
    _dataset_arguments(run)
    _runtime_arguments(run)
    run.add_argument("--models", nargs="+", required=True)
    run.add_argument("--evaluator-model", default=DEFAULT_EVALUATOR)
    run.add_argument("--tagger-model")
    run.add_argument("--batch-size", type=int, default=10)
    run.add_argument("--image-max-bytes", type=int, default=2_000_000)
    return parser


def _configuration(args: argparse.Namespace, aliases: list[str]):
    return load_provider_configuration(args.provider_config, aliases)


def _display(path: Path) -> str:
    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def _run_command(args: argparse.Namespace) -> int:
    if args.command == "predict":
        pairs = load_dataset(args.dataset_root, args.manifest)
        configuration = _configuration(args, list(args.models))
        for alias in args.models:
            path = generate_predictions(
                PredictionRunConfig(
                    pairs=pairs,
                    runtime_model=resolve_runtime_model(configuration, alias),
                    output_dir=args.output_dir,
                    workers=args.workers,
                    max_output_tokens=args.max_output_tokens,
                    image_max_bytes=args.image_max_bytes,
                    timeout=args.timeout,
                    attempts=args.attempts,
                    resume=args.resume,
                )
            )
            print(_display(path))
        return 0

    if args.command == "tag":
        configuration = _configuration(args, [args.tagger_model])
        path = tag_predictions(
            PredictionTaggingConfig(
                prediction_path=args.predictions,
                runtime_model=resolve_runtime_model(configuration, args.tagger_model),
                output_dir=args.output_dir,
                workers=args.workers,
                max_output_tokens=args.max_output_tokens,
                timeout=args.timeout,
                attempts=args.attempts,
                resume=args.resume,
            )
        )
        print(_display(path))
        return 0

    if args.command == "map":
        pairs = load_dataset(args.dataset_root, args.manifest)
        configuration = _configuration(args, [args.evaluator_model])
        path = map_predictions_to_golden(
            MappingConfig(
                pairs=pairs,
                prediction_path=args.predictions,
                tag_path=args.prediction_tags,
                runtime_model=resolve_runtime_model(configuration, args.evaluator_model),
                output_dir=args.output_dir,
                workers=args.workers,
                batch_size=args.batch_size,
                max_output_tokens=args.max_output_tokens,
                timeout=args.timeout,
                attempts=args.attempts,
                resume=args.resume,
            )
        )
        print(_display(path))
        return 0

    if args.command == "evaluate":
        pairs = load_dataset(args.dataset_root, args.manifest)
        configuration = _configuration(args, [args.evaluator_model])
        path = evaluate_subdimensions(
            SubdimensionEvaluationConfig(
                pairs=pairs,
                prediction_path=args.predictions,
                mapping_path=args.mapping,
                runtime_model=resolve_runtime_model(configuration, args.evaluator_model),
                output_dir=args.output_dir,
                workers=args.workers,
                max_output_tokens=args.max_output_tokens,
                timeout=args.timeout,
                attempts=args.attempts,
                resume=args.resume,
            )
        )
        metrics = load_and_compute_strict_metrics(args.mapping, path.relative_to(Path.cwd()))
        json_path, markdown_path, rendered = write_strict_report(
            metrics, args.output_dir, resume=args.resume
        )
        print(rendered)
        print(_display(json_path))
        print(_display(markdown_path))
        return 0

    if args.command == "run":
        pairs = load_dataset(args.dataset_root, args.manifest)
        tagger_alias = args.tagger_model or args.evaluator_model
        aliases = list(dict.fromkeys([*args.models, args.evaluator_model, tagger_alias]))
        configuration = _configuration(args, aliases)
        artifacts = run_pipeline(
            PipelineConfig(
                pairs=pairs,
                prediction_models=tuple(
                    resolve_runtime_model(configuration, alias) for alias in args.models
                ),
                evaluator_model=resolve_runtime_model(
                    configuration, args.evaluator_model
                ),
                tagger_model=resolve_runtime_model(configuration, tagger_alias),
                output_dir=args.output_dir,
                workers=args.workers,
                batch_size=args.batch_size,
                max_output_tokens=args.max_output_tokens,
                image_max_bytes=args.image_max_bytes,
                timeout=args.timeout,
                attempts=args.attempts,
                resume=args.resume,
            )
        )
        for model_artifacts in artifacts:
            for name, path in model_artifacts.items():
                print(f"{name}: {_display(path)}")
        return 0
    raise AssertionError(args.command)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run_command(args)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {redact_text(error)}", file=sys.stderr)
        return 2
