"""Multimodel visual-difference Prediction generation."""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .checkpointing import PairCheckpoint
from .config import RuntimeModel
from .dataset import dataset_fingerprint, require_relative_path
from .image_encoding import encode_image
from .io import canonical_sha256, file_sha256, publish_jsonl
from .prompting import load_prompt, prompt_sha256
from .providers import ModelAdapter, ModelRequest, complete_with_retries, create_adapter
from .redaction import redact_text
from .schemas import DatasetPair, Prediction

PREDICTION_STAGE = "prediction_generation"


@dataclass(frozen=True)
class PredictionRunConfig:
    pairs: tuple[DatasetPair, ...]
    runtime_model: RuntimeModel
    output_dir: Path
    workers: int = 1
    max_output_tokens: int = 32768
    image_max_bytes: int = 2_000_000
    timeout: float = 600.0
    attempts: int = 3
    resume: bool = False
    working_directory: Path | None = None
    adapter_factory: Callable[[], ModelAdapter] | None = None


def _output_root(config: PredictionRunConfig) -> Path:
    relative = require_relative_path(config.output_dir, "output directory")
    root = ((config.working_directory or Path.cwd()).resolve() / relative).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _extract_json(text: str) -> dict:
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
        raise ValueError("Prediction response must be a JSON object")
    return value


def normalize_predictions(payload: dict) -> tuple[Prediction, ...]:
    rows = payload.get("differences")
    if not isinstance(rows, list):
        raise ValueError("Prediction response has no differences array")
    output: list[Prediction] = []
    seen_text: set[str] = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Prediction {index} is not an object")
        description = str(row.get("description", "")).strip()
        if not description.startswith("In the reference image,"):
            raise ValueError(f"Prediction {index} does not start with the required form")
        if "In the candidate image," not in description:
            raise ValueError(f"Prediction {index} does not describe the candidate image")
        if description in seen_text:
            raise ValueError(f"Prediction {index} duplicates an earlier description")
        seen_text.add(description)
        output.append(Prediction(f"p{index}", description))
    return tuple(output)


def _run_fingerprint(config: PredictionRunConfig) -> str:
    return canonical_sha256(
        {
            "schema_version": 1,
            "stage": PREDICTION_STAGE,
            "dataset": dataset_fingerprint(config.pairs),
            "model": config.runtime_model.public_dict(),
            "prompt_sha256": prompt_sha256("prediction"),
            "max_output_tokens": config.max_output_tokens,
            "image_max_bytes": config.image_max_bytes,
        }
    )


def _pair_fingerprint(config: PredictionRunConfig, pair: DatasetPair) -> str:
    return canonical_sha256(
        {
            "pair": pair.public_dict(),
            "reference_sha256": file_sha256(pair.runtime_reference_image),
            "candidate_sha256": file_sha256(pair.runtime_candidate_image),
            "run_fingerprint": _run_fingerprint(config),
        }
    )


def _request_and_parse(
    adapter: ModelAdapter,
    request: ModelRequest,
    *,
    attempts: int,
    secret: str,
) -> tuple[tuple[Prediction, ...], dict]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = complete_with_retries(
                adapter, request, attempts=1, secrets=(secret,)
            )
            predictions = normalize_predictions(_extract_json(response.text))
            return predictions, response.usage
        except Exception as error:
            last_error = error
            if attempt < attempts:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(
        f"Prediction response invalid after {attempts} attempts: "
        + redact_text(last_error, (secret,))
    ) from None


def _generate_pair(
    config: PredictionRunConfig,
    pair: DatasetPair,
    adapter: ModelAdapter,
) -> dict:
    reference = encode_image(pair.runtime_reference_image, config.image_max_bytes)
    candidate = encode_image(pair.runtime_candidate_image, config.image_max_bytes)
    request = ModelRequest(
        system="You are a precise visual-difference detector. Return valid JSON only.",
        prompt=load_prompt("prediction"),
        images=(reference, candidate),
        max_output_tokens=config.max_output_tokens,
        temperature=0.0,
    )
    predictions, usage = _request_and_parse(
        adapter,
        request,
        attempts=config.attempts,
        secret=config.runtime_model.api_key,
    )
    return {
        "schema_version": 1,
        "stage": PREDICTION_STAGE,
        "pair_id": pair.pair_id,
        **config.runtime_model.public_dict(),
        "reference_image": pair.reference_image,
        "candidate_image": pair.candidate_image,
        "prompt_version": 1,
        "prompt_sha256": prompt_sha256("prediction"),
        "request_fingerprint": _pair_fingerprint(config, pair),
        "predictions": [item.to_dict() for item in predictions],
        "image_encoding": {
            "reference": {
                "mime_type": reference.mime_type,
                "width": reference.width,
                "height": reference.height,
                "encoded_bytes": len(reference.data),
            },
            "candidate": {
                "mime_type": candidate.mime_type,
                "width": candidate.width,
                "height": candidate.height,
                "encoded_bytes": len(candidate.data),
            },
        },
        "usage": usage,
    }


def generate_predictions(config: PredictionRunConfig) -> Path:
    if config.workers < 1:
        raise ValueError("workers must be at least one")
    output_root = _output_root(config)
    alias = config.runtime_model.profile.alias
    final_path = output_root / f"{alias}_diff_prediction.jsonl"
    run_fingerprint = _run_fingerprint(config)
    checkpoint = PairCheckpoint(
        output_root / ".diffbench" / alias / "prediction.pairs.jsonl",
        PREDICTION_STAGE,
        run_fingerprint,
    )
    completed = checkpoint.completed() if config.resume else {}
    if completed and not config.resume:
        raise FileExistsError("Prediction checkpoint exists; use resume")
    pair_by_id = {pair.pair_id: pair for pair in config.pairs}
    unknown = set(completed) - set(pair_by_id)
    if unknown:
        raise ValueError(f"Checkpoint contains unknown pair IDs: {sorted(unknown)}")
    for pair_id, row in completed.items():
        expected = _pair_fingerprint(config, pair_by_id[pair_id])
        if row.get("pair_fingerprint") != expected:
            raise ValueError(f"Pair fingerprint mismatch for {pair_id}")

    thread_state = threading.local()

    def adapter_for_thread() -> ModelAdapter:
        if not hasattr(thread_state, "adapter"):
            thread_state.adapter = (
                config.adapter_factory()
                if config.adapter_factory is not None
                else create_adapter(config.runtime_model, config.timeout)
            )
        return thread_state.adapter

    def worker(pair: DatasetPair) -> dict:
        return _generate_pair(config, pair, adapter_for_thread())

    pending = [pair for pair in config.pairs if pair.pair_id not in completed]
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        futures = {executor.submit(worker, pair): pair for pair in pending}
        for future in as_completed(futures):
            pair = futures[future]
            pair_fingerprint = _pair_fingerprint(config, pair)
            try:
                result = future.result()
            except Exception as error:
                safe_error = redact_text(error, (config.runtime_model.api_key,))
                checkpoint.append_error(pair.pair_id, pair_fingerprint, safe_error)
                errors.append(f"{pair.pair_id}: {safe_error}")
            else:
                checkpoint.append_success(pair.pair_id, pair_fingerprint, result)
                completed[pair.pair_id] = {
                    "pair_fingerprint": pair_fingerprint,
                    "result": result,
                }
    if errors:
        raise RuntimeError(
            f"Prediction generation failed for {len(errors)} pair(s); rerun with --resume"
        )
    rows = [completed[pair.pair_id]["result"] for pair in config.pairs]
    publish_jsonl(final_path, rows, resume=config.resume)
    return final_path
