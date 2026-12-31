from functools import lru_cache
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """Centralized application configuration."""

    APP_NAME: str = "Enterprise Presales Solution Architect Agent"
    ENVIRONMENT: str = "development"
    API_V1_PREFIX: str = "/api/v1"

    # PostgreSQL configuration
    POSTGRES_HOST: str = "db"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "presales_agent"
    POSTGRES_USER: str = "presales_app"
    POSTGRES_PASSWORD: str

    # Gemini AI configuration
    GEMINI_API_KEY: SecretStr | None = None
    GEMINI_MODEL: str = "gemini-3.8-flash"
    GEMINI_REASSESSMENT_FALLBACK_MODEL: str = "gemini-3.8-flash"

    # External web search configuration
    TAVILY_API_KEY: SecretStr | None = None
    TAVILY_BASE_URL: str = "https://api.tavily.com/search"
    TAVILY_SEARCH_TIMEOUT_SECONDS: float = Field(
        default=20.0,
        gt=0,
        le=60,
    )
    TAVILY_MAX_RESULTS: int = Field(
        default=10,
        ge=1,
        le=20,
    )

    # JWT authentication configuration
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15

    OEM_CATALOG_ADMIN_EMAILS: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def database_url(self) -> URL:
        """Build a database URL without manually encoding credentials."""
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        )

    @property
    def oem_catalog_admin_emails(self) -> set[str]:
        """Return normalized OEM catalogue administrator emails."""
        return {
            email.strip().lower()
            for email in self.OEM_CATALOG_ADMIN_EMAILS.split(",")
            if email.strip()
        }

@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()


settings = get_settings()
