"""Many-to-many Prediction-to-Golden primary-dimension evidence mapping."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkpointing import PairCheckpoint
from .config import RuntimeModel
from .dataset import dataset_fingerprint, require_relative_path
from .evidence import SUPPORT_RANK, VALID_SUPPORT, status_from_evidence
from .io import canonical_sha256, file_sha256, load_jsonl, publish_jsonl
from .prediction_tagging import _json_object
from .prompting import prompt_sha256, render_prompt
from .providers import ModelAdapter, ModelRequest, complete_with_retries, create_adapter
from .redaction import redact_text
from .schemas import DatasetPair
from .taxonomy import PRIMARY_DIMENSIONS, TAXONOMY_VERSION

MAPPING_STAGE = "prediction_golden_mapping"


@dataclass(frozen=True)
class MappingConfig:
    pairs: tuple[DatasetPair, ...]
    prediction_path: Path
    tag_path: Path
    runtime_model: RuntimeModel
    output_dir: Path
    workers: int = 1
    batch_size: int = 10
    max_output_tokens: int = 32768
    timeout: float = 600.0
    attempts: int = 3
    resume: bool = False
    working_directory: Path | None = None
    adapter_factory: Callable[[], ModelAdapter] | None = None


def _resolve_input(path: Path, label: str, cwd: Path) -> Path:
    relative = require_relative_path(path, label)
    resolved = (cwd / relative).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {relative}")
    return resolved


def _load_inputs(
    config: MappingConfig,
) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]], str]:
    cwd = (config.working_directory or Path.cwd()).resolve()
    prediction_path = _resolve_input(config.prediction_path, "Prediction file", cwd)
    tag_path = _resolve_input(config.tag_path, "Prediction tag file", cwd)
    prediction_rows = load_jsonl(prediction_path)
    tag_rows = load_jsonl(tag_path)
    expected_ids = [pair.pair_id for pair in config.pairs]
    if [row.get("pair_id") for row in prediction_rows] != expected_ids:
        raise ValueError("Prediction rows do not exactly match dataset manifest order")
    if [row.get("pair_id") for row in tag_rows] != expected_ids:
        raise ValueError("Prediction tag rows do not exactly match dataset manifest order")
    models = {str(row.get("model_name", "")) for row in prediction_rows}
    if len(models) != 1 or "" in models:
        raise ValueError("Prediction file must contain one model_name")
    prediction_model = models.pop()
    if any(row.get("prediction_model") != prediction_model for row in tag_rows):
        raise ValueError("Prediction tag model identity mismatch")
    return prediction_path, tag_path, prediction_rows, tag_rows, prediction_model


def _prediction_map(row: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for item in row.get("predictions", []):
        prediction_id = str(item.get("prediction_id", ""))
        difference = str(item.get("difference", ""))
        if not prediction_id or prediction_id in output or not difference:
            raise ValueError(f"Invalid Prediction item for pair {row.get('pair_id')}")
        output[prediction_id] = difference
    return output


def _tag_map(row: dict[str, Any], prediction_ids: set[str]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for item in row.get("prediction_tags", []):
        prediction_id = str(item.get("prediction_id", ""))
        dimensions = item.get("evaluation_dimensions")
        if (
            prediction_id not in prediction_ids
            or prediction_id in output
            or not isinstance(dimensions, list)
        ):
            raise ValueError(f"Invalid Prediction tag for pair {row.get('pair_id')}")
        output[prediction_id] = item
    if set(output) != prediction_ids:
        raise ValueError(f"Prediction tag coverage mismatch for pair {row.get('pair_id')}")
    return output


def _chunks(values: list[dict[str, str]], size: int) -> list[list[dict[str, str]]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def _build_prompt(
    dimension: str,
    golden: list[dict[str, str]],
    predictions: list[dict[str, str]],
) -> str:
    return render_prompt(
        "primary_mapping",
        dimension=dimension,
        golden=json.dumps(golden, ensure_ascii=False, indent=2),
        predictions=json.dumps(predictions, ensure_ascii=False, indent=2),
    )


def _validate_batch(
    payload: dict[str, Any],
    golden: list[dict[str, str]],
    predictions: list[dict[str, str]],
) -> dict[str, Any]:
    gold_ids = {item["difference_id"] for item in golden}
    prediction_ids = {item["prediction_id"] for item in predictions}
    raw_evidence = payload.get("gold_evidence")
    raw_unsupported = payload.get("unsupported_prediction_ids", [])
    if not isinstance(raw_evidence, list) or not isinstance(raw_unsupported, list):
        raise ValueError("Mapping response has invalid top-level fields")
    evidence_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_evidence:
        if not isinstance(item, dict):
            raise ValueError("Mapping evidence row must be an object")
        difference_id = str(item.get("difference_id", ""))
        if difference_id not in gold_ids or difference_id in evidence_by_id:
            raise ValueError(f"Unknown or duplicate Golden evidence ID: {difference_id}")
        support = str(item.get("support", "")).lower()
        if support not in VALID_SUPPORT:
            raise ValueError(f"Invalid support for {difference_id}: {support}")
        support_ids = [str(value) for value in item.get("support_prediction_ids", [])]
        error_ids = [str(value) for value in item.get("error_prediction_ids", [])]
        if (
            len(set(support_ids)) != len(support_ids)
            or len(set(error_ids)) != len(error_ids)
            or not set(support_ids).issubset(prediction_ids)
            or not set(error_ids).issubset(prediction_ids)
        ):
            raise ValueError(f"Invalid Prediction IDs in evidence for {difference_id}")
        same_target_error = bool(item.get("same_target_error", False))
        if same_target_error != bool(error_ids):
            raise ValueError(
                f"same_target_error and error_prediction_ids disagree for {difference_id}"
            )
        evidence_by_id[difference_id] = {
            "difference_id": difference_id,
            "support": support,
            "same_target_error": same_target_error,
            "support_prediction_ids": support_ids,
            "error_prediction_ids": error_ids,
            "reasoning": str(item.get("reasoning", "")).strip(),
        }
    unsupported = [str(value) for value in raw_unsupported]
    if len(set(unsupported)) != len(unsupported) or not set(unsupported).issubset(
        prediction_ids
    ):
        raise ValueError("Mapping response contains invalid unsupported Prediction IDs")
    normalized = [
        evidence_by_id.get(
            item["difference_id"],
            {
                "difference_id": item["difference_id"],
                "support": "none",
                "same_target_error": False,
                "support_prediction_ids": [],
                "error_prediction_ids": [],
                "reasoning": "No valid evidence row was returned.",
            },
        )
        for item in golden
    ]
    return {"gold_evidence": normalized, "unsupported_prediction_ids": unsupported}


def _call_mapping(
    config: MappingConfig,
    adapter: ModelAdapter,
    dimension: str,
    golden: list[dict[str, str]],
    predictions: list[dict[str, str]],
) -> dict[str, Any]:
    request = ModelRequest(
        system="You are a strict visual-difference benchmark evaluator. Return valid JSON only.",
        prompt=_build_prompt(dimension, golden, predictions),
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
            return _validate_batch(_json_object(response.text), golden, predictions)
        except Exception as error:
            last_error = error
            if attempt < config.attempts:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(
        f"Primary mapping failed after {config.attempts} attempts: "
        + redact_text(last_error, (config.runtime_model.api_key,))
    ) from None


def _map_dimension(
    config: MappingConfig,
    adapter: ModelAdapter,
    pair: DatasetPair,
    dimension: str,
    selected_predictions: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[str]]:
    golden = [
        {
            "difference_id": item.difference_id,
            "difference": item.difference,
            "dimension_reasoning": item.annotation_for(dimension).reasoning,
        }
        for item in pair.golden_differences
        if dimension in item.evaluation_dimensions
    ]
    aggregates = {
        item["difference_id"]: {
            "support": "none",
            "same_target_error": False,
            "support_prediction_ids": set(),
            "error_prediction_ids": set(),
            "reasoning": [],
        }
        for item in golden
    }
    unsupported: set[str] = set()
    if golden and selected_predictions:
        for batch in _chunks(selected_predictions, config.batch_size):
            judged = _call_mapping(config, adapter, dimension, golden, batch)
            for evidence in judged["gold_evidence"]:
                aggregate = aggregates[evidence["difference_id"]]
                if SUPPORT_RANK[evidence["support"]] > SUPPORT_RANK[aggregate["support"]]:
                    aggregate["support"] = evidence["support"]
                aggregate["same_target_error"] |= evidence["same_target_error"]
                aggregate["support_prediction_ids"].update(
                    evidence["support_prediction_ids"]
                )
                aggregate["error_prediction_ids"].update(
                    evidence["error_prediction_ids"]
                )
                if evidence["reasoning"] and evidence["reasoning"] not in aggregate["reasoning"]:
                    aggregate["reasoning"].append(evidence["reasoning"])
            unsupported.update(judged["unsupported_prediction_ids"])
    elif selected_predictions and not golden:
        unsupported.update(item["prediction_id"] for item in selected_predictions)

    results = []
    for item in golden:
        aggregate = aggregates[item["difference_id"]]
        support_ids = sorted(aggregate["support_prediction_ids"])
        error_ids = sorted(aggregate["error_prediction_ids"])
        results.append(
            {
                "difference_id": item["difference_id"],
                "difference": item["difference"],
                "dimension": dimension,
                "dimension_reasoning": item["dimension_reasoning"],
                "support": aggregate["support"],
                "same_target_error": aggregate["same_target_error"],
                "status": status_from_evidence(
                    aggregate["support"], aggregate["same_target_error"]
                ),
                "support_prediction_ids": support_ids,
                "error_prediction_ids": error_ids,
                "evidence_prediction_ids": sorted(set(support_ids) | set(error_ids)),
                "reasoning": aggregate["reasoning"],
            }
        )
    return results, sorted(unsupported)


def map_predictions_to_golden(config: MappingConfig) -> Path:
    if config.workers < 1 or config.batch_size < 1:
        raise ValueError("workers and batch_size must be at least one")
    cwd = (config.working_directory or Path.cwd()).resolve()
    prediction_path, tag_path, prediction_rows, tag_rows, prediction_model = _load_inputs(config)
    output_relative = require_relative_path(config.output_dir, "output directory")
    output_root = (cwd / output_relative).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    run_fingerprint = canonical_sha256(
        {
            "schema_version": 1,
            "stage": MAPPING_STAGE,
            "dataset": dataset_fingerprint(config.pairs),
            "prediction_sha256": file_sha256(prediction_path),
            "tag_sha256": file_sha256(tag_path),
            "evaluator": config.runtime_model.public_dict(),
            "taxonomy_version": TAXONOMY_VERSION,
            "prompt_sha256": prompt_sha256("primary_mapping"),
            "batch_size": config.batch_size,
        }
    )
    checkpoint = PairCheckpoint(
        output_root / ".diffbench" / prediction_model / "mapping.pairs.jsonl",
        MAPPING_STAGE,
        run_fingerprint,
    )
    completed = checkpoint.completed() if config.resume else {}
    prediction_by_id = {row["pair_id"]: row for row in prediction_rows}
    tags_by_id = {row["pair_id"]: row for row in tag_rows}
    pair_by_id = {pair.pair_id: pair for pair in config.pairs}
    if set(completed) - set(pair_by_id):
        raise ValueError("Mapping checkpoint contains unknown pair IDs")

    thread_state = threading.local()

    def adapter_for_thread() -> ModelAdapter:
        if not hasattr(thread_state, "adapter"):
            thread_state.adapter = (
                config.adapter_factory()
                if config.adapter_factory is not None
                else create_adapter(config.runtime_model, config.timeout)
            )
        return thread_state.adapter

    def inputs_for(pair: DatasetPair) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        prediction_map = _prediction_map(prediction_by_id[pair.pair_id])
        tag_map = _tag_map(tags_by_id[pair.pair_id], set(prediction_map))
        return prediction_map, tag_map

    def pair_fingerprint(pair: DatasetPair) -> str:
        return canonical_sha256(
            {
                "run_fingerprint": run_fingerprint,
                "pair": pair.public_dict(),
                "golden": [item.to_dict() for item in pair.golden_differences],
                "prediction": prediction_by_id[pair.pair_id],
                "tags": tags_by_id[pair.pair_id],
            }
        )

    for pair_id, item in completed.items():
        if item.get("pair_fingerprint") != pair_fingerprint(pair_by_id[pair_id]):
            raise ValueError(f"Mapping checkpoint mismatch for {pair_id}")

    def worker(pair: DatasetPair) -> dict[str, Any]:
        prediction_map, tag_map = inputs_for(pair)
        primary_results: list[dict[str, Any]] = []
        unsupported: dict[str, list[str]] = {}
        adapter = adapter_for_thread()
        for dimension in PRIMARY_DIMENSIONS:
            selected = [
                {"prediction_id": prediction_id, "difference": difference}
                for prediction_id, difference in prediction_map.items()
                if dimension in tag_map[prediction_id]["evaluation_dimensions"]
            ]
            results, unsupported_ids = _map_dimension(
                config, adapter, pair, dimension, selected
            )
            primary_results.extend(results)
            unsupported[dimension] = unsupported_ids
        return {
            "schema_version": 1,
            "stage": MAPPING_STAGE,
            "pair_id": pair.pair_id,
            "prediction_model": prediction_model,
            "evaluator": config.runtime_model.public_dict(),
            "prompt_sha256": prompt_sha256("primary_mapping"),
            "primary_results": primary_results,
            "unsupported_prediction_ids": unsupported,
        }

    pending = [pair for pair in config.pairs if pair.pair_id not in completed]
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        futures = {executor.submit(worker, pair): pair for pair in pending}
        for future in as_completed(futures):
            pair = futures[future]
            fingerprint = pair_fingerprint(pair)
            try:
                result = future.result()
            except Exception as error:
                safe = redact_text(error, (config.runtime_model.api_key,))
                checkpoint.append_error(pair.pair_id, fingerprint, safe)
                errors.append(pair.pair_id)
            else:
                checkpoint.append_success(pair.pair_id, fingerprint, result)
                completed[pair.pair_id] = {
                    "pair_fingerprint": fingerprint,
                    "result": result,
                }
    if errors:
        raise RuntimeError(
            f"Primary mapping failed for {len(errors)} pair(s); rerun with --resume"
        )
    final = output_root / f"{prediction_model}_prediction_golden_mapping.jsonl"
    publish_jsonl(
        final,
        [completed[pair.pair_id]["result"] for pair in config.pairs],
        resume=config.resume,
    )
    return final
