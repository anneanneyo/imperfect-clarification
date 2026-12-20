from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL, make_url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True, env_ignore_empty=True
    )

    api_username: Annotated[str, Field(min_length=1, max_length=64)] = "anna"
    api_password: Annotated[SecretStr, Field(min_length=16, max_length=512)]
    jwt_secret: Annotated[SecretStr, Field(min_length=32)]
    token_ttl_minutes: Annotated[int, Field(ge=1, le=1440)] = 60
    database_url: SecretStr | None = None
    postgres_password: SecretStr | None = None
    results_dir: Path = Path("results")

    def sqlalchemy_url(self) -> URL:
        if self.database_url is not None:
            return make_url(self.database_url.get_secret_value())
        if self.postgres_password is not None:
            return URL.create(
                "postgresql+psycopg",
                username="clarification",
                password=self.postgres_password.get_secret_value(),
                host="db",
                database="clarification",
            )
        return make_url("sqlite:///./checkpoint4.sqlite3")
