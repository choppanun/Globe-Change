.PHONY: setup dev dev-backend dev-frontend test test-backend test-frontend lint lint-backend lint-frontend test-ml lint-ml ml-data train eval clean-cache

# Install backend (uv) and frontend (npm) dependencies.
setup:
	cd backend && uv sync
	cd frontend && npm ci
	cd ml && uv sync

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

test-ml:
	cd ml && uv run pytest

lint-ml:
	cd ml && uv run ruff check . && uv run mypy src

# Learned detector: download OSCD + build L2A-realigned pairs, train, evaluate.
ml-data:
	cd ml && uv run python -m gc_ml.oscd && uv run python -m gc_ml.prepare

train:
	cd ml && uv run python -m gc_ml.train

eval:
	cd ml && uv run python -m gc_ml.evaluate

clean-cache:
	rm -rf backend/.cache
