# Contributing to AI Cyberbullying Guardian

Thank you for your interest in contributing! Bug reports, documentation improvements, dataset evaluations, and code enhancements are all welcome.

## Getting Started

1. **Fork** the repository and clone your fork locally.
2. **Create a branch** for your change:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the existing test suite** to make sure your environment is set up properly:
   ```bash
   python -m pytest -v
   ```

## Development Guidelines

- Keep code modular and type-annotated (`src/preprocessing.py`, `src/model.py`, `cli.py`, `train.py`, `cyberbullying_detection.py`).
- Avoid introducing data leakage: fit vectorizers, scalers, and estimators strictly on training splits inside scikit-learn `Pipeline` / `ColumnTransformer` objects.
- Keep all Tkinter UI updates on the main thread (use `root.after()` instead of calling widget methods from worker threads).
- Add or update tests in `tests/test_pipeline.py` for any behavior change or bug fix.
- Update `README.md` if you change CLI flags, dependencies, or reported metrics.

## Submitting a Pull Request

1. Verify syntax and tests pass locally:
   ```bash
   python -m py_compile cyberbullying_detection.py cli.py train.py src/preprocessing.py src/model.py tests/test_pipeline.py
   python -m pytest -v
   ```
2. Commit your changes with a clear, concise message.
3. Open a Pull Request against `main` using the PR template and link any related issue.
