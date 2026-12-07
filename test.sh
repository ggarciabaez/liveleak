uv run pytest -q
uv run --no-project --with ruff ruff check --isolated tests
uv run --no-project mypy backend/backend.py  # If the venv is not active, this fails!
uv run tests/smoke.py  # only works if the backend is active
