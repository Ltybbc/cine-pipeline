.PHONY: check lint typecheck test test-integration

UV_RUN := uv run $(if $(wildcard .venv),--no-sync,)

check: lint typecheck test

lint:
	$(UV_RUN) ruff check .

typecheck:
	$(UV_RUN) mypy src

test:
	$(UV_RUN) pytest tests/unit

test-integration:
	$(UV_RUN) pytest tests/integration
