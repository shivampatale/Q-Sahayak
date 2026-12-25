from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "Q-Sahayak API"
    api_prefix: str = "/api/v1"
    database_url: str = "sqlite:///./qsahayak.db"
    jwt_secret: str = "dev-secret-key-change-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    use_quantum: bool = True
    schemes_file: str = str(Path(__file__).resolve().parents[3] / "data" / "schemes" / "schemes.json")

    class Config:
        env_file = ".env"


settings = Settings()
