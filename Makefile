.PHONY: test test-backend lint-backend clean-cache

test: test-backend

test-backend:
	cd backend && uv run pytest

lint-backend:
	cd backend && uv run ruff check . && uv run mypy src

clean-cache:
	rm -rf backend/.cache
