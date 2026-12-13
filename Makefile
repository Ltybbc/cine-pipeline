.PHONY: check lint typecheck test test-integration

check: lint typecheck test

lint:
	uv run ruff check .

typecheck:
	uv run mypy src

test:
	uv run pytest tests/unit

test-integration:
	uv run pytest tests/integration
