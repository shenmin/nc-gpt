# Contributing

Thank you for contributing to nc-GPT.

## Development Setup

Use Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build appropriate for the local driver when GPU
training is required.

## Change Guidelines

- Submit only code, configuration, tests, and documentation. Do not submit
  training data, even if redistribution is permitted.
- When changing data preparation, link to upstream datasets and document their
  immutable revisions and provenance.
- Keep token arrays, trained tokenizers, checkpoints, weights, logs, generated
  samples, evaluation reports, and release manifests out of Git.
- Add or update focused verification for behavior changes.
- Update both `README.md` and `README.CN.md` when project status or commands
  change.

Before opening a pull request, run:

```powershell
.\.venv\Scripts\python -m compileall ncgpt scripts
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python scripts\inspect_model.py --config configs\train_smoke.yaml
```

Describe the change, its reason, verification performed, and any effect on
data provenance, checkpoint compatibility, or GPU memory use.

## Licensing

Unless explicitly stated otherwise, submitted code and documentation are
licensed under Apache-2.0. Do not submit code that cannot be distributed under
that license. Third-party code must retain its required notices.
