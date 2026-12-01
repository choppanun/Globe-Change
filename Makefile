.PHONY: setup dev dev-backend dev-frontend test test-backend test-frontend lint lint-backend lint-frontend clean-cache

# Install backend (uv) and frontend (npm) dependencies.
setup:
	cd backend && uv sync
	cd frontend && npm ci

# Backend on :8000, frontend on :5173 (proxies /api and /results to the backend).
dev:
	$(MAKE) -j2 dev-backend dev-frontend

dev-backend:
	cd backend && uv run uvicorn globe_change.api.app:app --reload --port 8000

dev-frontend:
	cd frontend && npm run dev

test: test-backend test-frontend

test-backend:
	cd backend && uv run pytest

test-frontend:
	cd frontend && npx vitest run

lint: lint-backend lint-frontend

lint-backend:
	cd backend && uv run ruff check . && uv run mypy src

lint-frontend:
	cd frontend && npx tsc --noEmit && npx eslint .

clean-cache:
	rm -rf backend/.cache
