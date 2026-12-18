# Contributing

Use Python 3.11 or newer. Install development dependencies with `pip install -e '.[dev]'`.
Before submitting changes, run:

```bash
pytest
ruff check .
python scripts/check_release.py
```

Do not commit datasets, model outputs, checkpoints, credentials, local endpoint configuration, or machine-specific paths. Changes to prompts, taxonomy, schemas, or strict metric definitions must include regression tests and a version update.
