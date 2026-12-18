"""Hierarchical primary and subdimension tagging for Predictions only."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkpointing import PairCheckpoint
from .config import RuntimeModel
from .dataset import require_relative_path
from .io import canonical_sha256, file_sha256, load_jsonl, publish_jsonl
from .prompting import prompt_sha256, render_prompt
from .providers import ModelAdapter, ModelRequest, complete_with_retries, create_adapter
from .redaction import redact_text
from .schemas import DimensionAnnotation
from .taxonomy import TAXONOMY, TAXONOMY_VERSION

TAGGING_STAGE = "prediction_hierarchy_tagging"


@dataclass(frozen=True)
class PredictionTaggingConfig:
    prediction_path: Path
    runtime_model: RuntimeModel
    output_dir: Path
    workers: int = 1
    max_output_tokens: int = 32768
    timeout: float = 600.0
    attempts: int = 3
    resume: bool = False
    working_directory: Path | None = None
    adapter_factory: Callable[[], ModelAdapter] | None = None


def _resolve_relative(path: Path, label: str, cwd: Path) -> Path:
    relative = require_relative_path(path, label)
    resolved = (cwd / relative).resolve()
    if label != "output directory" and not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {relative}")
    return resolved


def _json_object(text: str) -> dict[str, Any]:
    cleaned = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.IGNORECASE
    )
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("Tagger response must be a JSON object")
    return value


def _taxonomy_text() -> str:
    return "\n".join(
        [
            f"- {dimension}:"
            + "".join(
                f"\n  - {child}: {description}"
                for child, description in children.items()
            )
            for dimension, children in TAXONOMY.items()
        ]
    )


def _prediction_items(row: dict[str, Any]) -> list[dict[str, str]]:
    raw = row.get("predictions")
    if not isinstance(raw, list):
        raise ValueError(f"Prediction row {row.get('pair_id')} has no predictions array")
    output = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Prediction item must be an object")
        prediction_id = str(item.get("prediction_id", "")).strip()
        difference = str(item.get("difference", "")).strip()
        if not prediction_id or prediction_id in seen or not difference:
            raise ValueError("Prediction IDs must be unique and text must be non-empty")
        seen.add(prediction_id)
        output.append({"prediction_id": prediction_id, "difference": difference})
    return output


def build_tagging_prompt(predictions: list[dict[str, str]]) -> str:
    return render_prompt(
        "prediction_tags",
        taxonomy=_taxonomy_text(),
        predictions=json.dumps(predictions, ensure_ascii=False, indent=2),
    )


def validate_prediction_tags(
    payload: dict[str, Any], predictions: list[dict[str, str]]
) -> list[dict[str, Any]]:
    rows = payload.get("prediction_tags")
    if not isinstance(rows, list):
        raise ValueError("Tagger response has no prediction_tags array")
    source = {item["prediction_id"]: item for item in predictions}
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Prediction tag row must be an object")
        prediction_id = str(row.get("prediction_id", "")).strip()
        if prediction_id not in source or prediction_id in output:
            raise ValueError(f"Unknown or duplicate tagged Prediction: {prediction_id}")
        raw_annotations = row.get("evaluation_dimension_reasoning")
        if not isinstance(raw_annotations, list) or not raw_annotations:
            raise ValueError(f"Prediction {prediction_id} has no dimension annotations")
        annotations = tuple(
            DimensionAnnotation.from_mapping(item) for item in raw_annotations
        )
        dimensions = [annotation.dimension for annotation in annotations]
        if len(set(dimensions)) != len(dimensions):
            raise ValueError(f"Prediction {prediction_id} repeats a dimension")
        canonical = [dimension for dimension in TAXONOMY if dimension in dimensions]
        by_dimension = {item.dimension: item for item in annotations}
        output[prediction_id] = {
            "prediction_id": prediction_id,
            "difference": source[prediction_id]["difference"],
            "evaluation_dimensions": canonical,
            "evaluation_dimension_reasoning": [
                by_dimension[dimension].to_dict() for dimension in canonical
            ],
        }
    if set(output) != set(source):
        raise ValueError(
            f"Tagger omitted Prediction IDs: {sorted(set(source) - set(output))}"
        )
    return [output[item["prediction_id"]] for item in predictions]


def _run_fingerprint(config: PredictionTaggingConfig, prediction_path: Path) -> str:
    return canonical_sha256(
        {
            "schema_version": 1,
            "stage": TAGGING_STAGE,
            "prediction_sha256": file_sha256(prediction_path),
            "tagger": config.runtime_model.public_dict(),
            "taxonomy_version": TAXONOMY_VERSION,
            "prompt_sha256": prompt_sha256("prediction_tags"),
            "max_output_tokens": config.max_output_tokens,
        }
    )


def _call_tagger(
    config: PredictionTaggingConfig,
    adapter: ModelAdapter,
    predictions: list[dict[str, str]],
) -> list[dict[str, Any]]:
    if not predictions:
        return []
    request = ModelRequest(
        system="You are a strict taxonomy annotator. Return valid JSON only.",
        prompt=build_tagging_prompt(predictions),
        max_output_tokens=config.max_output_tokens,
        temperature=0.0,
    )
    last_error: Exception | None = None
    for attempt in range(1, config.attempts + 1):
        try:
            response = complete_with_retries(
                adapter,
                request,
                attempts=1,
                secrets=(config.runtime_model.api_key,),
            )
            return validate_prediction_tags(_json_object(response.text), predictions)
        except Exception as error:
            last_error = error
            if attempt < config.attempts:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(
        f"Prediction tagging failed after {config.attempts} attempts: "
        + redact_text(last_error, (config.runtime_model.api_key,))
    ) from None


def tag_predictions(config: PredictionTaggingConfig) -> Path:
    if config.workers < 1:
        raise ValueError("workers must be at least one")
    cwd = (config.working_directory or Path.cwd()).resolve()
    prediction_path = _resolve_relative(config.prediction_path, "Prediction file", cwd)
    output_root = _resolve_relative(config.output_dir, "output directory", cwd)
    output_root.mkdir(parents=True, exist_ok=True)
    prediction_rows = load_jsonl(prediction_path)
    if not prediction_rows:
        raise ValueError("Prediction file is empty")
    pair_ids = [str(row.get("pair_id", "")) for row in prediction_rows]
    if any(not pair_id for pair_id in pair_ids) or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("Prediction file has empty or duplicate pair IDs")
    prediction_models = {str(row.get("model_name", "")) for row in prediction_rows}
    if len(prediction_models) != 1 or "" in prediction_models:
        raise ValueError("Prediction file must contain one model_name")
    prediction_model = prediction_models.pop()
    run_fingerprint = _run_fingerprint(config, prediction_path)
    checkpoint = PairCheckpoint(
        output_root / ".diffbench" / prediction_model / "tagging.pairs.jsonl",
        TAGGING_STAGE,
        run_fingerprint,
    )
    completed = checkpoint.completed() if config.resume else {}
    row_by_id = {str(row["pair_id"]): row for row in prediction_rows}
    if set(completed) - set(row_by_id):
        raise ValueError("Tag checkpoint contains unknown pair IDs")
    for pair_id, item in completed.items():
        expected = canonical_sha256(
            {"run_fingerprint": run_fingerprint, "prediction": row_by_id[pair_id]}
        )
        if item.get("pair_fingerprint") != expected:
            raise ValueError(f"Tag checkpoint mismatch for {pair_id}")

    thread_state = threading.local()

    def adapter_for_thread() -> ModelAdapter:
        if not hasattr(thread_state, "adapter"):
            thread_state.adapter = (
                config.adapter_factory()
                if config.adapter_factory is not None
                else create_adapter(config.runtime_model, config.timeout)
            )
        return thread_state.adapter

    def worker(row: dict[str, Any]) -> dict[str, Any]:
        predictions = _prediction_items(row)
        return {
            "schema_version": 1,
            "stage": TAGGING_STAGE,
            "pair_id": row["pair_id"],
            "prediction_model": prediction_model,
            "tagger": config.runtime_model.public_dict(),
            "taxonomy_version": TAXONOMY_VERSION,
            "prompt_sha256": prompt_sha256("prediction_tags"),
            "prediction_tags": _call_tagger(
                config, adapter_for_thread(), predictions
            ),
        }

    pending = [row for row in prediction_rows if row["pair_id"] not in completed]
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        futures = {executor.submit(worker, row): row for row in pending}
        for future in as_completed(futures):
            row = futures[future]
            pair_id = str(row["pair_id"])
            pair_fingerprint = canonical_sha256(
                {"run_fingerprint": run_fingerprint, "prediction": row}
            )
            try:
                result = future.result()
            except Exception as error:
                safe = redact_text(error, (config.runtime_model.api_key,))
                checkpoint.append_error(pair_id, pair_fingerprint, safe)
                errors.append(pair_id)
            else:
                checkpoint.append_success(pair_id, pair_fingerprint, result)
                completed[pair_id] = {
                    "pair_fingerprint": pair_fingerprint,
                    "result": result,
                }
    if errors:
        raise RuntimeError(
            f"Prediction tagging failed for {len(errors)} pair(s); rerun with --resume"
        )
    final = output_root / f"{prediction_model}_prediction_tags.jsonl"
    publish_jsonl(
        final,
        [completed[pair_id]["result"] for pair_id in pair_ids],
        resume=config.resume,
    )
    return final
