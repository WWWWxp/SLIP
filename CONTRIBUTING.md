# Contributing

Install and run the checks before opening a pull request:

```bash
python -m pip install -e ".[datasets,dev]"
python -m pytest -q
ruff check src tests examples
```

VAE integrations should use the adapter contract and include a CPU-only mocked test. Do not commit checkpoints,
generated audio, private datasets, or credentials.

The SLIP definition is fixed. Changes to neighbor selection, interpolation, HuBERT extraction, pooling, or Fréchet
estimation change the metric and must be reviewed as such.
