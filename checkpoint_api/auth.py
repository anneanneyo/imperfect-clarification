from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated, cast

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings
from .schemas import LoginRequest, TokenResponse

ISSUER = "imperfect-clarification"
AUDIENCE = "checkpoint-api"
ALGORITHM = "HS256"
WRITE_SCOPE = "experiments:write"

bearer = HTTPBearer(
    scheme_name="JWT",
    bearerFormat="JWT",
    auto_error=False,
    description="Получите access_token через POST /token и вставьте его в поле Authorize.",
)


def get_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


AppSettings = Annotated[Settings, Depends(get_settings)]


def unauthorized(message: str) -> HTTPException:
    return HTTPException(status_code=401, detail=message, headers={"WWW-Authenticate": "Bearer"})


def issue_token(credentials: LoginRequest, settings: Settings) -> TokenResponse:
    user_valid = compare_digest(credentials.username.encode(), settings.api_username.encode())
    password_valid = compare_digest(
        credentials.password.get_secret_value().encode(),
        settings.api_password.get_secret_value().encode(),
    )
    if not (user_valid and password_valid):
        raise unauthorized("Неверное имя пользователя или пароль")
    now = datetime.now(UTC)
    ttl = timedelta(minutes=settings.token_ttl_minutes)
    token = jwt.encode(
        {
            "sub": settings.api_username,
            "iss": ISSUER,
            "aud": AUDIENCE,
            "iat": now,
            "exp": now + ttl,
            "scope": WRITE_SCOPE,
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=ALGORITHM,
    )
    return TokenResponse(access_token=token, expires_in=int(ttl.total_seconds()))


def require_editor(
    settings: AppSettings,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    if credentials is None:
        raise unauthorized("Укажите токен доступа")
    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            audience=AUDIENCE,
            issuer=ISSUER,
            options={"require": ["sub", "exp", "iat", "iss", "aud"]},
        )
    except jwt.InvalidTokenError as exc:
        raise unauthorized("Токен недействителен или истёк") from exc
    if claims["sub"] != settings.api_username:
        raise unauthorized("Токен недействителен")
    scope = claims.get("scope")
    if not isinstance(scope, str) or WRITE_SCOPE not in scope.split():
        raise HTTPException(status_code=403, detail="Для запуска нужен доступ experiments:write")
