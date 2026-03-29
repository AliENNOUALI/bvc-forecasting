# Contributing Guide

Thank you for your interest in contributing to this project.

## How to Contribute

1. Fork the repository.
2. Create a branch from `main`:
   - `feat/your-feature-name`
   - `fix/your-fix-name`
3. Make focused changes with clear commit messages.
4. Open a Pull Request with a short description of:
   - What changed
   - Why it changed
   - How it was tested

## Local Setup

```bash
git clone <your-fork-url>
cd bvc-forecasting
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Development Conventions

- Keep functions small and well typed when possible.
- Add docstrings for public functions and modules.
- Avoid introducing data leakage in modelling pipelines.
- Keep notebooks reproducible and ordered (`01` to `05`).

## Pull Request Checklist

- [ ] Code is focused and minimal
- [ ] No secrets or credentials added
- [ ] Documentation updated when behavior changes
- [ ] Notebook outputs are not unnecessarily large
- [ ] Backward compatibility considered

## Reporting Bugs

Please open an issue with:

- Environment (OS, Python version)
- Steps to reproduce
- Expected behavior
- Actual behavior
- Relevant logs/screenshots
