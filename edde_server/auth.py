"""API token auth (same contract as the Image-Orientation API: Bearer or X-API-Key)."""
from __future__ import annotations

import hmac
import logging
from typing import Mapping, Optional

from starlette.responses import JSONResponse

_logger = logging.getLogger(__name__)

# "/" stays public for health checks, but answers only status/service/version without the
# token (app.py). The docs pages hold no data.
PUBLIC_PATHS = frozenset({"/", "/docs", "/docs/oauth2-redirect", "/openapi.json", "/redoc"})
MIN_TOKEN_LENGTH = 16
ALLOW_NO_AUTH_ENV = "EDDE_ALLOW_NO_AUTH"
_MAKE_ONE = 'python -c "import secrets; print(secrets.token_hex(32))"'


def token_from_headers(headers: dict) -> Optional[str]:
    auth = headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip() or None
    return headers.get("x-api-key", "").strip() or None


def token_matches(headers, token: Optional[str]) -> bool:
    given = token_from_headers(headers)
    return bool(given and token and hmac.compare_digest(given.encode(), token.encode()))


def require_token(token: Optional[str], environ: Mapping[str, str]) -> None:
    """Startup rule (review major #2): the server never runs on a network without a token.
    Only an explicit EDDE_ALLOW_NO_AUTH=1 (environment, never config.ini) starts it open."""
    if not token:
        if str(environ.get(ALLOW_NO_AUTH_ENV, "")).strip() == "1":
            _logger.warning(
                "API token authentication is OFF (%s=1): anyone who can reach this port can "
                "upload, read and delete batches. Local development only.", ALLOW_NO_AUTH_ENV,
            )
            return
        raise RuntimeError(
            "No API token: set EDDE_API_TOKEN or [EDDE_SERVER] api_token (at least "
            f"{MIN_TOKEN_LENGTH} characters; make one with {_MAKE_ONE}). For local development "
            f"only, {ALLOW_NO_AUTH_ENV}=1 starts the server without one."
        )
    if len(token) < MIN_TOKEN_LENGTH:
        raise RuntimeError(
            f"The API token must be at least {MIN_TOKEN_LENGTH} characters (it has {len(token)}); "
            f"make one with {_MAKE_ONE}"
        )
    _logger.info("API token authentication enabled")


class ApiTokenMiddleware:
    """Pure ASGI (streamed upload bodies pass through untouched). No token = auth off."""

    def __init__(self, app, token: Optional[str]):
        self.app = app
        self.token = token or None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not self.token or scope["path"] in PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if token_matches(headers, self.token):
            await self.app(scope, receive, send)
            return
        response = JSONResponse(
            status_code=401,
            content={
                "error": {
                    "code": "UNAUTHORIZED",
                    "message": "Missing or invalid API token",
                    "details": {"hint": "Send Authorization: Bearer <token> or X-API-Key: <token>"},
                }
            },
        )
        await response(scope, receive, send)
