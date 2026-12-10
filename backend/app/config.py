from pathlib import Path
from typing import Literal
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env files."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    google_api_key: str = ""
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-4-hydrogen"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    gemini_thinking_level: Literal["low", "medium", "high", "xhigh"] = "low"
    gemini_embedding_model: str = "models/gemini-embedding-001"
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_top_k: int = 5
    rrf_k: int = 60
    data_dir: Path = BACKEND_DIR / "data"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @field_validator("data_dir", mode="before")
    @classmethod
    def _resolve_data_dir(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return BACKEND_DIR / path
        return path

    @property
    def resolved_api_key(self) -> str:
        """Return configured Google/Gemini API key or empty string."""
        return (self.google_api_key or self.gemini_api_key).strip()

    @property
    def is_api_key_configured(self) -> bool:
        """Return True when a non-placeholder Gemini API key is set."""
        key = self.resolved_api_key
        return bool(key) and key != "sua_chave_gemini_aqui"

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


def get_settings() -> Settings:
    """Create a Settings instance."""
    return Settings()
