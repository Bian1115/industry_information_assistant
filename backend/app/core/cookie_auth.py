"""Cookie 身份凭证与写请求来源检查；浏览器负责携带凭证，服务器负责验证。"""

import os
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from core.security import ACCESS_TOKEN_EXPIRE_MINUTES

AUTH_COOKIE_NAME = "auth_session"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _origin(value: str, *, referer: bool = False) -> str | None:
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            return None
        if parts.username or parts.password or parts.fragment:
            return None
        if not referer and (parts.path not in {"", "/"} or parts.query):
            return None
        port = parts.port or (443 if parts.scheme == "https" else 80)
        return f"{parts.scheme}://{parts.hostname.lower()}:{port}"
    except ValueError:
        return None


def allowed_origins() -> list[str]:
    """默认只同源；额外允许的浏览器来源必须显式列举，不允许通配符。"""
    values = [item.strip().rstrip("/") for item in os.getenv("AUTH_ALLOWED_ORIGINS", "").split(",") if item.strip()]
    if any(_origin(item) is None or "*" in item for item in values):
        raise ValueError("AUTH_ALLOWED_ORIGINS 必须是明确的 http/https 来源，不得使用通配符")
    return values


def set_login_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        AUTH_COOKIE_NAME, token, max_age=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        httponly=True, secure=True, samesite="lax", path="/",
    )
    response.headers["Cache-Control"] = "no-store"


def clear_login_cookie(response: Response) -> None:
    response.delete_cookie(AUTH_COOKIE_NAME, path="/", httponly=True, secure=True, samesite="lax")
    response.headers["Cache-Control"] = "no-store"


class WriteOriginMiddleware:
    """进入写接口前比较 Origin，缺失时检查 Referer；两者都无则拒绝。"""

    def __init__(self, app, origins: list[str]):
        self.app = app
        self.origins = {_origin(value) for value in origins}

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS:
            request = Request(scope)
            origin_header = request.headers.get("origin")
            origin = (
                _origin(origin_header) if origin_header is not None
                else _origin(request.headers.get("referer", ""), referer=True)
            )
            # 同源代理须保留浏览器访问的 Host；仅信任服务器配置的额外来源。
            target = _origin(f"{request.url.scheme}://{request.url.netloc}")
            if origin is None or origin not in self.origins | {target}:
                response = JSONResponse({"detail": "请求来源不受信任"}, status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def configure_browser_security(app: FastAPI) -> None:
    origins = allowed_origins()
    app.add_middleware(WriteOriginMiddleware, origins=origins)
    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Last-Event-ID"],
    )
