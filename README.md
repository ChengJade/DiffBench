# DiffBench: How Well Do MLLMs Understand Visual Differences?

This is the official evaluation repository for **DiffBench**. Given a reference document and a reconstruction, a multimodal model describes the visible differences. DiffBench measures how completely and accurately those descriptions cover the annotated differences.

[arXiv](https://arxiv.org/abs/2612.30043) · [Project page](https://chengjade.github.io/DiffBench/) · [Dataset on Hugging Face](https://huggingface.co/datasets/JadeCheng/DiffBench) · [Evaluation prompts](src/diffbench/prompts/) · [License](LICENSE)

**578 document pairs** · **12,267 verified differences** · **4 dimensions** · **16 subdimensions**

Use [the full pipeline](#run-the-full-evaluation) to benchmark a model from images. If you already have DiffBench prediction files, [start at the tagging stage](#evaluate-existing-predictions). The leaderboard's **Overall** score is the **Primary macro** strict accuracy.

## Installation

Use Python 3.11 or newer. Run all commands from the repository root after cloning.

```bash
git clone https://github.com/ChengJade/DiffBench.git
cd DiffBench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m diffbench --help
```

To test the pipeline offline with synthetic examples and a mock model, run the following commands. No dataset or API credentials are needed for this test.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

## Prepare the dataset

Download the evaluation files from [JadeCheng/DiffBench](https://huggingface.co/datasets/JadeCheng/DiffBench).

```bash
python -m pip install -U huggingface_hub
hf download JadeCheng/DiffBench --repo-type dataset --local-dir dataset
```

If you already have a local copy, place it under `dataset/` or link it with `ln -s /path/to/DiffBench-dataset dataset`. The CLI expects a **relative** dataset root and resolves the manifest inside it. Use `--manifest manifest.jsonl` with `--dataset-root dataset`.

Each line in [the manifest](https://huggingface.co/datasets/JadeCheng/DiffBench/blob/main/manifest.jsonl) identifies a pair and its annotations. For example, pair 0 has the following record.

```json
{"pair_id":"0","reference_image":"pairs/0/reference_image.png","candidate_image":"pairs/0/candidate_image.png","golden_differences_path":"pairs/0/differences.json"}
```

Check the local files before making any model calls. The full release should print `578 pairs, 12,267 differences`.

```bash
python - <<'PY'
from diffbench.dataset import load_dataset

pairs = load_dataset("dataset", "manifest.jsonl")
count = sum(len(pair.golden_differences) for pair in pairs)
print(f"{len(pairs)} pairs, {count:,} differences")
PY
```

## Configure the models

The **prediction model** receives both images. The **tagger** classifies the predicted descriptions. The **evaluator** matches them to the annotations and judges the evidence. The last two stages use text. The CLI uses the evaluator as the tagger when `--tagger-model` is omitted from `run`.

Copy [providers.example.toml](providers.example.toml) and edit the model entries in your copy.

```bash
cp providers.example.toml providers.toml
```

The commands below use the example aliases `example-chat-model` and `gpt-5.6-sol`. Set each `api_model` to a model ID available from your provider. The first alias uses an OpenAI-compatible vision endpoint. The second is the default evaluator alias and uses the OpenAI Responses API in the template. Choose a supported reasoning effort for each endpoint.

```toml
[models."example-chat-model"]
provider = "compat"
api_model = "vendor/model-name"
protocol = "chat_completions"
reasoning_effort = "none"

[models."gpt-5.6-sol"]
provider = "openai"
api_model = "gpt-5.6-sol"
protocol = "responses"
reasoning_effort = "high"
```

Set credentials in your shell or secret manager. The CLI reads the named environment variables directly and does not automatically load a `.env` file.

| Model role in this example | Required environment variables |
| --- | --- |
| Vision model | `COMPAT_API_KEY`, `COMPAT_API_BASE_URL` |
| Tagger and evaluator | `OPENAI_API_KEY` |

For an OpenAI-only setup, set the prediction entry to `provider = "openai"` and `protocol = "responses"` with your vision model ID. Both roles then use `OPENAI_API_KEY`. For Anthropic or Google, install `python -m pip install -e '.[all-providers]'` and use the corresponding profiles in the template. Model aliases determine output filenames, so keep vendor names containing slashes in `api_model`.

## Run the full evaluation

The following command runs prediction, tagging, matching, and scoring for all pairs. These steps make API calls and can incur charges. To check your setup on one pair first, run `head -n 1 dataset/manifest.jsonl > dataset/smoke.jsonl` and use `--manifest smoke.jsonl --output-dir outputs/smoke` in place of the corresponding arguments below.

```bash
python -m diffbench run \
  --dataset-root dataset \
  --manifest manifest.jsonl \
  --models example-chat-model \
  --tagger-model gpt-5.6-sol \
  --evaluator-model gpt-5.6-sol \
  --provider-config providers.toml \
  --output-dir outputs \
  --workers 4 \
  --resume
```

Read the report with `cat outputs/example-chat-model_strict_results.md`. To compare several models, pass additional configured aliases after `--models`. The pipeline processes each model separately and uses `--workers` for concurrent pairs.

To resume an interrupted run, repeat the same command with `--resume`. Checkpoints live under `outputs/.diffbench/`. Use a new output directory if you change the manifest, model configuration, or prompts.

## Evaluate existing predictions

If you already have `outputs/example-chat-model_diff_prediction.jsonl` from DiffBench, skip **Predict**. Use the same manifest and pair order throughout. The commands below use the filenames for `example-chat-model`. Substitute your alias in every filename when evaluating a different model.

### Predict

The model sees the reference image first and the candidate second. The [prediction prompt](src/diffbench/prompts/prediction.txt) specifies the response format. The encoder preserves pixel dimensions and may re-encode images to meet the byte limit.

```bash
python -m diffbench predict \
  --dataset-root dataset --manifest manifest.jsonl \
  --models example-chat-model --provider-config providers.toml \
  --output-dir outputs --workers 4 --resume
```

### Tag

The tagger assigns dimensions to each prediction. Primary tags route descriptions to matching judges. Predicted subdimension tags are diagnostic metadata.

```bash
python -m diffbench tag \
  --predictions outputs/example-chat-model_diff_prediction.jsonl \
  --tagger-model gpt-5.6-sol --provider-config providers.toml \
  --output-dir outputs --workers 4 --resume
```

### Map

The evaluator matches predictions to annotated differences within each primary dimension. A prediction can support multiple differences, and several predictions can jointly describe one difference.

```bash
python -m diffbench map \
  --dataset-root dataset --manifest manifest.jsonl \
  --predictions outputs/example-chat-model_diff_prediction.jsonl \
  --prediction-tags outputs/example-chat-model_prediction_tags.jsonl \
  --evaluator-model gpt-5.6-sol --provider-config providers.toml \
  --output-dir outputs --workers 4 --resume
```

### Evaluate

The evaluator uses the evidence selected during mapping to assess each annotated subdimension. This command also computes the primary and subdimension scores and writes both reports.

```bash
python -m diffbench evaluate \
  --dataset-root dataset --manifest manifest.jsonl \
  --predictions outputs/example-chat-model_diff_prediction.jsonl \
  --mapping outputs/example-chat-model_prediction_golden_mapping.jsonl \
  --evaluator-model gpt-5.6-sol --provider-config providers.toml \
  --output-dir outputs --workers 4 --resume
```

## Read the results

Each filename starts with the prediction model alias. For example, `outputs/example-chat-model_strict_results.json` contains the machine-readable scores.

| File suffix | Contents |
| --- | --- |
| `_diff_prediction.jsonl` | Model descriptions for each image pair |
| `_prediction_tags.jsonl` | Predicted dimensions and subdimensions |
| `_prediction_golden_mapping.jsonl` | Matches, evidence, and primary judgments |
| `_subdimension_evidence.jsonl` | Judgments for the annotated subdimensions |
| `_strict_results.md` | Human-readable accuracy tables |
| `_strict_results.json` | Counts, status breakdowns, and accuracy fractions |

**Strict accuracy** is the fraction of annotated units that the evaluator marks `fully_clean`. A description must cover the difference completely and without error. Partial coverage, a description containing an error, an incorrect description, and an unmentioned difference all receive zero credit.

A difference annotated with both Relation and Visual Properties contributes one unit to each. This yields **16,231 primary units** across the 12,267 differences. Each annotated subdimension is scored separately under its parent. The released annotations fix the denominators.

| Dimension | Primary units | Subdimensions |
| --- | ---: | --- |
| Layout | 893 | Page geometry, layout skeleton, global composition |
| Relation | 6,345 | Position, alignment, spacing, topology, flow |
| Content Integrity | 2,441 | Text and data, visual content, symbols and graphics, structured content |
| Visual Properties | 6,552 | Color and appearance, typography, size and shape, border and effects |

**Primary macro** gives each of the four dimension accuracies equal weight. **Primary micro** pools all units before dividing. Empty categories are excluded from macro averages. To print the leaderboard's Overall percentage from the full run, use the following command.

```bash
python - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("outputs/example-chat-model_strict_results.json").read_text())
print(f"Overall: {report['primary']['macro']['strict_accuracy']:.2%}")
PY
```

For reproducible comparisons, record the dataset revision, code commit, model IDs, reasoning settings, and judge configuration alongside the reports.

## Citation

```bibtex
@misc{cheng2026diffbench,
  title  = {{DiffBench}: How Well Do {MLLMs} Understand Visual Differences?},
  author = {Cheng, Yu and Wu, Wenshan and Jiang, Jin and Yang, Haolin and
            Huang, Yupan and Xia, Yan and Cui, Lei and Wei, Furu},
  year   = {2026},
  eprint = {2612.30043},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url    = {https://arxiv.org/abs/2612.30043}
}
```

## License

The evaluation code is released under the [MIT License](LICENSE). The dataset has separate [rights and attribution information](https://huggingface.co/datasets/JadeCheng/DiffBench/blob/main/DATA_RIGHTS.md).
