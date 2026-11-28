from __future__ import annotations

from urllib.parse import parse_qs

from htmltools import tags
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, RedirectResponse
from starlette.routing import Route

from connectors.config import env
from engine.site_accounts import (
    SESSION_SECONDS,
    SITE_ACCOUNTS,
    AccountInputError,
    AccountRateLimit,
)


COOKIE = "market_advisor_session"


def secure_cookie(connection: HTTPConnection) -> bool:
    return connection.url.scheme in {"https", "wss"} or env("AUTH_SECURE_COOKIE").lower() == "true"


def same_origin(connection: HTTPConnection) -> bool:
    scheme = "https" if secure_cookie(connection) else "http"
    return connection.headers.get("origin") == f"{scheme}://{connection.url.netloc}"


def session_token(connection: HTTPConnection) -> str:
    if connection.scope["type"] == "websocket" and not same_origin(connection):
        return ""
    return connection.cookies.get(COOKIE, "")


def account_page(zh: bool, register: bool = False, account=None, error: str = "", status: int = 200):
    title = ("创建账户" if register else "邮箱登录") if zh else ("Create account" if register else "Email sign in")
    lang = "zh" if zh else "en"
    home = f"/?lang={lang}"
    target = "/account/register" if register else "/account/login"
    other = "/account/login" if register else "/account/register"
    close = "返回市场首页" if zh else "Back to market"
    if account:
        title = "我的账户" if zh else "My account"
        body = tags.div(
            tags.p(account.email),
            tags.form(
                tags.input(type="hidden", name="lang", value=lang),
                tags.button("退出登录" if zh else "Sign out", type="submit"),
                action="/account/logout", method="post",
            ),
        )
    else:
        body = tags.div(
            tags.div(error, role="alert", class_="error") if error else None,
            tags.form(
                tags.input(type="hidden", name="lang", value=lang),
                tags.label("邮箱" if zh else "Email", for_="email"),
                tags.input(id="email", type="email", name="email", autocomplete="username", maxlength="254", required=True),
                tags.label("密码" if zh else "Password", for_="password"),
                tags.input(id="password", type="password", name="password",
                           autocomplete="new-password" if register else "current-password",
                           minlength="12" if register else None, maxlength="128", required=True),
                tags.p("密码至少 12 个字符。" if zh else "Use at least 12 characters.", class_="hint") if register else None,
                tags.button(title, type="submit"),
                action=target, method="post",
            ),
            tags.a(
                ("已有账户？登录" if register else "创建账户") if zh else ("Already have an account? Sign in" if register else "Create account"),
                href=f"{other}?lang={lang}", class_="switch",
            ),
        )
    content = tags.html(
        tags.head(
            tags.meta(charset="utf-8"),
            tags.meta(name="viewport", content="width=device-width, initial-scale=1"),
            tags.title(f"{title} | AI Market Advisor"),
            tags.style("""
                * { box-sizing: border-box; }
                body { margin: 0; color: #e7f8ee; background: #08100c; color-scheme: dark;
                       font: 15px/1.5 system-ui, sans-serif; }
                main { width: min(100% - 32px, 420px); margin: clamp(24px, 10vh, 100px) auto;
                       padding: 24px; background: #0f1b14; border: 1px solid #285a3c; border-radius: 8px; }
                h1 { margin: 16px 0 22px; font-size: 25px; }
                a { color: #92dfac; }
                form { display: grid; gap: 8px; }
                label:not(:first-of-type) { margin-top: 6px; }
                input, button { width: 100%; min-width: 0; min-height: 44px; border: 1px solid #386649;
                                border-radius: 5px; font: inherit; padding: 8px 12px; }
                input { background: #08120c; color: inherit; }
                button { margin-top: 10px; background: #25854a; color: #fff; font-weight: 650; cursor: pointer; }
                .hint { color: #a3c3ad; font-size: 13px; margin: 0; }
                .error { color: #ffb6a6; margin-bottom: 14px; }
                .switch { display: inline-block; margin-top: 18px; }
                p { overflow-wrap: anywhere; }
            """),
        ),
        tags.body(tags.main(tags.a(close, href=home), tags.h1(title), body)),
        lang="zh-CN" if zh else "en",
    )
    return HTMLResponse("<!doctype html>" + str(content), status_code=status, headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
        # Keep the Origin header on same-origin form submissions for CSRF checks.
        "Referrer-Policy": "same-origin",
    })


def account_get(request: Request):
    account = SITE_ACCOUNTS.current(session_token(request))
    return account_page(request.query_params.get("lang") == "zh", request.url.path.endswith("/register"), account)


async def account_post(request: Request):
    if not same_origin(request):
        return HTMLResponse("Invalid request origin.", status_code=403)
    if request.headers.get("content-type", "").split(";", 1)[0] != "application/x-www-form-urlencoded":
        return HTMLResponse("Unsupported form encoding.", status_code=415)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            return HTMLResponse("Form too large.", status_code=413)
        body.extend(chunk)
    try:
        fields = parse_qs(body.decode(), max_num_fields=5, encoding="utf-8", errors="strict")
    except (UnicodeError, ValueError):
        return HTMLResponse("Invalid form.", status_code=400)
    form = {key: values[0] for key, values in fields.items()}
    zh = form.get("lang") == "zh"
    path = request.url.path
    register = path.endswith("/register")
    previous_token = session_token(request)
    response = RedirectResponse("/?lang=zh" if zh else "/", status_code=303, headers={"Cache-Control": "no-store"})
    secure = secure_cookie(request)
    if path.endswith("/logout"):
        await run_in_threadpool(SITE_ACCOUNTS.end_session, previous_token)
        response.delete_cookie(COOKIE, secure=secure, httponly=True, samesite="lax")
        return response

    client = request.client.host if request.client else "unknown"
    email, password = form.get("email", ""), form.get("password", "")
    try:
        await run_in_threadpool(SITE_ACCOUNTS.record_attempt, client)
        if register:
            account = await run_in_threadpool(SITE_ACCOUNTS.register, email, password)
        else:
            account = await run_in_threadpool(SITE_ACCOUNTS.authenticate, email, password)
    except AccountRateLimit:
        return account_page(zh, register, error="尝试次数过多，请 15 分钟后再试。" if zh else "Too many attempts. Try again in 15 minutes.", status=429)
    except AccountInputError as exc:
        messages = {
            "email": ("输入有效的邮箱地址。", "Enter a valid email address."),
            "password": ("密码须为 12 至 128 个字符。", "Use 12 to 128 characters for your password."),
            "unavailable": ("无法使用该邮箱创建账户。", "An account could not be created with that email."),
        }
        return account_page(zh, register, error=messages[str(exc)][0 if zh else 1], status=400)
    if account is None:
        return account_page(zh, error="邮箱或密码不正确。" if zh else "Email or password is incorrect.", status=401)
    token = await run_in_threadpool(SITE_ACCOUNTS.start_session, account, previous_token)
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, secure=secure, httponly=True, samesite="lax")
    return response


def attach_account_routes(app) -> None:
    SITE_ACCOUNTS.initialize()
    app.starlette_app.add_middleware(BaseHTTPMiddleware, dispatch=prevent_page_caching)
    app.starlette_app.router.routes[0:0] = [
        Route(path, account_get, methods=["GET"]) for path in ("/account", "/account/login", "/account/register")
    ] + [
        Route(path, account_post, methods=["POST"]) for path in ("/account/login", "/account/register", "/account/logout")
    ]


async def prevent_page_caching(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/":
        response.headers["Cache-Control"] = "private, no-store"
    return response
