"""Golden-scoped subdimension evaluation using frozen primary evidence."""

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
from .evidence import VALID_STATUSES, VALID_SUPPORT, status_from_evidence
from .io import canonical_sha256, file_sha256, load_jsonl, publish_jsonl
from .prediction_tagging import _json_object
from .prompting import prompt_sha256, render_prompt
from .providers import ModelAdapter, ModelRequest, complete_with_retries, create_adapter
from .redaction import redact_text
from .schemas import DatasetPair
from .taxonomy import TAXONOMY_VERSION

SUBDIMENSION_STAGE = "golden_subdimension_evaluation"


@dataclass(frozen=True)
class SubdimensionEvaluationConfig:
    pairs: tuple[DatasetPair, ...]
    prediction_path: Path
    mapping_path: Path
    runtime_model: RuntimeModel
    output_dir: Path
    workers: int = 1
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


def _prediction_map(row: dict[str, Any]) -> dict[str, str]:
    output = {}
    for item in row.get("predictions", []):
        prediction_id = str(item.get("prediction_id", ""))
        difference = str(item.get("difference", ""))
        if not prediction_id or prediction_id in output or not difference:
            raise ValueError(f"Invalid Prediction item for pair {row.get('pair_id')}")
        output[prediction_id] = difference
    return output


def _mapping_index(row: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    output = {}
    for item in row.get("primary_results", []):
        key = (str(item.get("difference_id", "")), str(item.get("dimension", "")))
        if not all(key) or key in output:
            raise ValueError(f"Invalid primary mapping unit for pair {row.get('pair_id')}")
        if item.get("status") not in VALID_STATUSES:
            raise ValueError(f"Invalid primary status for {key}")
        output[key] = item
    return output


def should_inherit(status: str, children: tuple[str, ...]) -> bool:
    return len(children) == 1 or status in {"fully_clean", "not_mentioned"}


def _inherited_results(status: str, children: tuple[str, ...]) -> list[dict[str, Any]]:
    support = (
        "full"
        if status in {"fully_clean", "fully_with_error"}
        else "partial"
        if status in {"partial_clean", "partial_with_error"}
        else "none"
    )
    same_target_error = status in {
        "fully_with_error",
        "partial_with_error",
        "incorrect",
    }
    return [
        {
            "subdimension": child,
            "support": support,
            "same_target_error": same_target_error,
            "status": status,
            "strict_correct": status == "fully_clean",
            "source": "inherited",
            "reasoning": "Inherited from the frozen primary result.",
        }
        for child in children
    ]


def _validate_refinement(
    payload: dict[str, Any], children: tuple[str, ...]
) -> list[dict[str, Any]]:
    rows = payload.get("subdimension_results")
    if not isinstance(rows, list):
        raise ValueError("Subdimension response has no subdimension_results array")
    found: dict[str, dict[str, Any]] = {}
    for item in rows:
        if not isinstance(item, dict):
            raise ValueError("Subdimension result must be an object")
        child = str(item.get("subdimension", ""))
        support = str(item.get("support", "")).lower()
        if child not in children or child in found or support not in VALID_SUPPORT:
            raise ValueError(f"Invalid subdimension result: {child}")
        same_target_error = bool(item.get("same_target_error", False))
        status = status_from_evidence(support, same_target_error)
        found[child] = {
            "subdimension": child,
            "support": support,
            "same_target_error": same_target_error,
            "status": status,
            "strict_correct": status == "fully_clean",
            "source": "refinement_judge",
            "reasoning": str(item.get("reasoning", "")).strip(),
        }
    if set(found) != set(children):
        raise ValueError(
            f"Subdimension judge omitted labels: {sorted(set(children) - set(found))}"
        )
    return [found[child] for child in children]


def _refine(
    config: SubdimensionEvaluationConfig,
    adapter: ModelAdapter,
    dimension: str,
    golden: dict[str, Any],
    children: tuple[str, ...],
    evidence: list[dict[str, str]],
) -> list[dict[str, Any]]:
    prompt = render_prompt(
        "subdimension_refinement",
        dimension=dimension,
        golden=json.dumps(golden, ensure_ascii=False, indent=2),
        subdimensions=json.dumps(list(children), ensure_ascii=False),
        evidence=json.dumps(evidence, ensure_ascii=False, indent=2),
    )
    request = ModelRequest(
        system="You are a strict visual-difference benchmark evaluator. Return valid JSON only.",
        prompt=prompt,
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
            return _validate_refinement(_json_object(response.text), children)
        except Exception as error:
            last_error = error
            if attempt < config.attempts:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(
        f"Subdimension refinement failed after {config.attempts} attempts: "
        + redact_text(last_error, (config.runtime_model.api_key,))
    ) from None


def evaluate_subdimensions(config: SubdimensionEvaluationConfig) -> Path:
    if config.workers < 1:
        raise ValueError("workers must be at least one")
    cwd = (config.working_directory or Path.cwd()).resolve()
    prediction_path = _resolve_input(config.prediction_path, "Prediction file", cwd)
    mapping_path = _resolve_input(config.mapping_path, "mapping file", cwd)
    prediction_rows = load_jsonl(prediction_path)
    mapping_rows = load_jsonl(mapping_path)
    expected_ids = [pair.pair_id for pair in config.pairs]
    if [row.get("pair_id") for row in prediction_rows] != expected_ids:
        raise ValueError("Prediction rows do not exactly match dataset manifest order")
    if [row.get("pair_id") for row in mapping_rows] != expected_ids:
        raise ValueError("Mapping rows do not exactly match dataset manifest order")
    models = {str(row.get("model_name", "")) for row in prediction_rows}
    if len(models) != 1 or "" in models:
        raise ValueError("Prediction file must contain one model_name")
    prediction_model = models.pop()
    if any(row.get("prediction_model") != prediction_model for row in mapping_rows):
        raise ValueError("Mapping model identity mismatch")
    output_relative = require_relative_path(config.output_dir, "output directory")
    output_root = (cwd / output_relative).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    prediction_by_id = {row["pair_id"]: row for row in prediction_rows}
    mapping_by_id = {row["pair_id"]: row for row in mapping_rows}
    pair_by_id = {pair.pair_id: pair for pair in config.pairs}
    run_fingerprint = canonical_sha256(
        {
            "schema_version": 1,
            "stage": SUBDIMENSION_STAGE,
            "dataset": dataset_fingerprint(config.pairs),
            "prediction_sha256": file_sha256(prediction_path),
            "mapping_sha256": file_sha256(mapping_path),
            "evaluator": config.runtime_model.public_dict(),
            "taxonomy_version": TAXONOMY_VERSION,
            "prompt_sha256": prompt_sha256("subdimension_refinement"),
        }
    )
    checkpoint = PairCheckpoint(
        output_root / ".diffbench" / prediction_model / "subdimensions.pairs.jsonl",
        SUBDIMENSION_STAGE,
        run_fingerprint,
    )
    completed = checkpoint.completed() if config.resume else {}
    if set(completed) - set(pair_by_id):
        raise ValueError("Subdimension checkpoint contains unknown pair IDs")

    def pair_fingerprint(pair: DatasetPair) -> str:
        return canonical_sha256(
            {
                "run_fingerprint": run_fingerprint,
                "pair": pair.public_dict(),
                "golden": [item.to_dict() for item in pair.golden_differences],
                "prediction": prediction_by_id[pair.pair_id],
                "mapping": mapping_by_id[pair.pair_id],
            }
        )

    for pair_id, item in completed.items():
        if item.get("pair_fingerprint") != pair_fingerprint(pair_by_id[pair_id]):
            raise ValueError(f"Subdimension checkpoint mismatch for {pair_id}")

    thread_state = threading.local()

    def adapter_for_thread() -> ModelAdapter:
        if not hasattr(thread_state, "adapter"):
            thread_state.adapter = (
                config.adapter_factory()
                if config.adapter_factory is not None
                else create_adapter(config.runtime_model, config.timeout)
            )
        return thread_state.adapter

    def worker(pair: DatasetPair) -> dict[str, Any]:
        predictions = _prediction_map(prediction_by_id[pair.pair_id])
        primary = _mapping_index(mapping_by_id[pair.pair_id])
        expected_keys = {
            (gold.difference_id, dimension)
            for gold in pair.golden_differences
            for dimension in gold.evaluation_dimensions
        }
        if set(primary) != expected_keys:
            raise ValueError(f"Primary mapping units do not match Golden units for {pair.pair_id}")
        child_results: list[dict[str, Any]] = []
        adapter = adapter_for_thread()
        for gold in pair.golden_differences:
            for annotation in gold.dimension_annotations:
                mapping = primary[(gold.difference_id, annotation.dimension)]
                evidence_ids = [str(value) for value in mapping["evidence_prediction_ids"]]
                if not set(evidence_ids).issubset(predictions):
                    raise ValueError(
                        f"Mapping references unknown Prediction IDs for {pair.pair_id}"
                    )
                evidence = [
                    {"prediction_id": value, "difference": predictions[value]}
                    for value in evidence_ids
                ]
                children = annotation.subdimensions
                if should_inherit(mapping["status"], children):
                    results = _inherited_results(mapping["status"], children)
                else:
                    results = _refine(
                        config,
                        adapter,
                        annotation.dimension,
                        {
                            "difference_id": gold.difference_id,
                            "difference": gold.difference,
                            "dimension_reasoning": annotation.reasoning,
                        },
                        children,
                        evidence,
                    )
                for result in results:
                    child_results.append(
                        {
                            "difference_id": gold.difference_id,
                            "difference": gold.difference,
                            "dimension": annotation.dimension,
                            "subdimension": result["subdimension"],
                            "primary_status": mapping["status"],
                            "evidence_prediction_ids": evidence_ids,
                            **{
                                key: value
                                for key, value in result.items()
                                if key != "subdimension"
                            },
                        }
                    )
        return {
            "schema_version": 1,
            "stage": SUBDIMENSION_STAGE,
            "pair_id": pair.pair_id,
            "prediction_model": prediction_model,
            "evaluator": config.runtime_model.public_dict(),
            "prompt_sha256": prompt_sha256("subdimension_refinement"),
            "subdimension_results": child_results,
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
            f"Subdimension evaluation failed for {len(errors)} pair(s); rerun with --resume"
        )
    final = output_root / f"{prediction_model}_subdimension_evidence.jsonl"
    publish_jsonl(
        final,
        [completed[pair.pair_id]["result"] for pair in config.pairs],
        resume=config.resume,
    )
    return final
