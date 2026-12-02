"""
config.py
---------
Centralised settings loader using Pydantic BaseSettings.
Import `settings` anywhere in the app to access typed configuration values.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings — populated from .env file or environment variables.
    Pydantic validates types automatically at startup.
    """

    # Groq Cloud LLM
    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"

    # Google Gemini Embeddings
    gemini_api_key: str
    gemini_embedding_model: str = "gemini-embedding-001"

    # Supabase
    supabase_url: str
    supabase_key: str
    supabase_service_key: str = ""

    # Frontend / CORS
    frontend_url: str = ""

    # Brevo transactional email (optional)
    brevo_api_key: str = ""
    brevo_sender_email: str = "no-reply@pdfintellect.com"
    brevo_sender_name: str = "PDF Intellect"

    # Redis & Worker mode (optional)
    redis_url: str = ""
    use_external_worker: bool = False

    model_config = SettingsConfigDict(
        env_file=(".env", "backend/.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


def get_settings() -> Settings:
    """Lazy settings accessor so importing this module does not fail before dotenv loads."""
    return Settings()
