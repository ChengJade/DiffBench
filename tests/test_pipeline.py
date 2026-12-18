from __future__ import annotations

import json
from pathlib import Path

import pytest

from diffbench.dataset import load_dataset
from diffbench.io import load_jsonl
from diffbench.orchestrator import PipelineConfig, run_pipeline
from tests.helpers import UnifiedFakeAdapter, make_dataset, runtime


def _contains_forbidden_metric_key(value) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if "weighted" in lowered or lowered in {"score", "weight", "weights"}:
                return True
            if _contains_forbidden_metric_key(child):
                return True
    if isinstance(value, list):
        return any(_contains_forbidden_metric_key(child) for child in value)
    return False


def test_full_fake_pipeline_and_resume(tmp_path: Path) -> None:
    make_dataset(tmp_path)
    pairs = load_dataset("dataset", "manifest.jsonl", working_directory=tmp_path)
    model = runtime("model-a")
    judge = runtime("judge")
    config = PipelineConfig(
        pairs=pairs,
        prediction_models=(model,),
        evaluator_model=judge,
        tagger_model=judge,
        output_dir=Path("outputs"),
        workers=2,
        working_directory=tmp_path,
        adapter_factories={
            "model-a": UnifiedFakeAdapter,
            "judge": UnifiedFakeAdapter,
        },
    )
    artifacts = run_pipeline(config)[0]
    assert artifacts["predictions"].name == "model-a_diff_prediction.jsonl"
    assert artifacts["prediction_tags"].name == "model-a_prediction_tags.jsonl"
    assert artifacts["mapping"].name == "model-a_prediction_golden_mapping.jsonl"
    assert artifacts["subdimensions"].name == "model-a_subdimension_evidence.jsonl"
    assert all(len(load_jsonl(path)) == 3 for path in artifacts.values() if path.suffix == ".jsonl")

    tags = load_jsonl(artifacts["prediction_tags"])
    assert tags[0]["prediction_tags"][0]["evaluation_dimensions"] == ["relation"]
    assert tags[0]["prediction_tags"][0]["evaluation_dimension_reasoning"][0][
        "subdimensions"
    ] == ["position"]

    metrics = json.loads(artifacts["strict_json"].read_text(encoding="utf-8"))
    assert metrics["primary"]["dimensions"]["relation"]["strict_accuracy"] == 1.0
    assert metrics["primary"]["dimensions"]["layout"]["strict_accuracy"] is None
    assert metrics["primary"]["micro"]["strict_accuracy"] == pytest.approx(0.5)
    assert metrics["subdimensions"]["micro"]["strict_accuracy"] == pytest.approx(0.6)
    assert not _contains_forbidden_metric_key(metrics)
    report = artifacts["strict_markdown"].read_text(encoding="utf-8")
    assert "Primary micro" in report
    assert "Subdimension macro" in report
    assert "weighted" not in report.lower()

    checkpoint = tmp_path / "outputs/.diffbench/model-a/prediction.pairs.jsonl"
    before = checkpoint.read_text(encoding="utf-8")
    resumed = PipelineConfig(**{**config.__dict__, "resume": True})
    run_pipeline(resumed)
    assert checkpoint.read_text(encoding="utf-8") == before


def test_public_artifacts_contain_no_absolute_paths_or_secret(tmp_path: Path) -> None:
    make_dataset(tmp_path)
    pairs = load_dataset("dataset", "manifest.jsonl", working_directory=tmp_path)
    config = PipelineConfig(
        pairs=pairs,
        prediction_models=(runtime("model-a"),),
        evaluator_model=runtime("judge"),
        tagger_model=runtime("judge"),
        output_dir=Path("outputs"),
        working_directory=tmp_path,
        adapter_factories={"model-a": UnifiedFakeAdapter, "judge": UnifiedFakeAdapter},
    )
    artifacts = run_pipeline(config)[0]
    for path in artifacts.values():
        text = path.read_text(encoding="utf-8")
        assert str(tmp_path) not in text
        assert "test-secret" not in text
