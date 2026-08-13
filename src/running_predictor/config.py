from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    data_dir: Path = Path("~/data/running-predictor")

    # garmin-running-data and weather-context each have their own Settings keyed on a
    # bare DATA_DIR env var, resolved relative to cwd — fine standalone, but when this
    # repo imports both as libraries from its own cwd, calling their get_settings()
    # directly would silently resolve both to *this* repo's DATA_DIR instead of theirs
    # (their real data goes undetected, not an error — see git history for the bug
    # this caused). Explicit, distinctly-named fields here, defaulting to those repos'
    # own conventional defaults, sidestep the collision entirely.
    garmin_data_dir: Path = Path("~/data/garmin-running-data")
    weather_data_dir: Path = Path("~/data/weather-context")

    @field_validator("data_dir", "garmin_data_dir", "weather_data_dir")
    @classmethod
    def _expand_data_dir(cls, value: Path) -> Path:
        # Pydantic doesn't expand `~` on Path fields automatically — without this,
        # "~/..." resolves relative to cwd instead of home.
        return value.expanduser()

    @property
    def training_examples_path(self) -> Path:
        return self.data_dir / "training_examples.parquet"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()
