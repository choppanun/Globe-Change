"""Runtime settings, read from the environment and `backend/.env`."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Part of the result-cache key. Bump whenever processing output changes,
# so stale cached results are never served.
PIPELINE_VERSION = "1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    spacetrack_user: str | None = None
    spacetrack_password: str | None = None
    cache_dir: Path = Path(".cache")
    models_dir: Path = Path("models")  # urban.onnx + urban.json from `make train`
