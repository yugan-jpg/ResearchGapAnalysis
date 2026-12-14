import hashlib
import json
import re
import secrets
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from threading import BoundedSemaphore

from fastapi import APIRouter, HTTPException, Request, Response
from pymongo.errors import PyMongoError
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.core.passwords import normalize_email, password_hash, validate_password
from app.db.mongodb import get_database


router = APIRouter(prefix="/auth", tags=["authentication"])
SESSION_COOKIE = "research_session"
SESSION_LIFETIME = timedelta(hours=8)
_password_slots = BoundedSemaphore(2)


@contextmanager
def auth_database():
    try:
        yield get_database()
    except (PyMongoError, RuntimeError) as exc:
        raise HTTPException(503, "The account service is temporarily unavailable. Please try again.") from exc


def check_session_request(request: Request) -> None:
    if request.url.scheme != "https" and request.url.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise HTTPException(403, "Account access requires HTTPS.")
    origin = request.headers.get("origin")
    if origin is not None and origin != get_settings().frontend_url:
        raise HTTPException(403, "This origin cannot access account sessions.")


def session_key(request: Request) -> str | None:
    token = request.cookies.get(SESSION_COOKIE, "")
    if re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        return hashlib.sha256(token.encode("ascii")).hexdigest()
    return None


def cookie_options(request: Request) -> dict:
    return {"path": request.url.path.rsplit("/", 1)[0], "httponly": True,
            "secure": request.url.scheme == "https", "samesite": "strict"}


async def read_credentials(request: Request) -> tuple[str, str]:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send sign-in details as JSON.")
    body = bytearray()
    async for part in request.stream():
        if len(body) + len(part) > 4096:
            raise HTTPException(413, "Sign-in details are too long.")
        body.extend(part)
    try:
        payload = json.loads(body)
        if not isinstance(payload, dict) or not all(isinstance(payload.get(field), str) for field in ("email", "password")):
            raise ValueError
        email, password = normalize_email(payload["email"]), payload["password"]
        validate_password(password)
    except (ValueError, RecursionError):
        # Default request validation can echo invalid input. Credentials must never appear in errors.
        raise HTTPException(422, "Enter a valid email address and password.") from None
    return email, password


def begin_session(email: str, password: str, previous_key: str | None) -> str:
    if not _password_slots.acquire(blocking=False):
        raise HTTPException(429, "Sign-in is busy. Please try again shortly.")
    try:
        with auth_database() as database:
            user = database.auth_users.find_one({"_id": email})
            # Perform the same password check for unknown accounts.
            salt, expected = (user["salt"], user["password_hash"]) if user else (bytes(16), bytes(32))
            valid = secrets.compare_digest(password_hash(password, salt), expected)
            if not valid or user is None:
                raise HTTPException(401, "Email or password is incorrect.")
            token = secrets.token_urlsafe(32)
            database.auth_sessions.insert_one({
                "_id": hashlib.sha256(token.encode("ascii")).hexdigest(),
                "email": email,
                "expires_at": datetime.now(timezone.utc) + SESSION_LIFETIME,
            })
            if previous_key:
                database.auth_sessions.delete_one({"_id": previous_key})
            return token
    finally:
        _password_slots.release()


@router.post("/login")
async def login(request: Request, response: Response) -> dict[str, str]:
    check_session_request(request)
    email, password = await read_credentials(request)
    token = await run_in_threadpool(begin_session, email, password, session_key(request))
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(SESSION_COOKIE, token, **cookie_options(request))
    return {"email": email}


@router.get("/session")
def session(request: Request, response: Response) -> dict[str, str | None]:
    check_session_request(request)
    response.headers["Cache-Control"] = "no-store"
    key = session_key(request)
    if key is not None:
        with auth_database() as database:
            record = database.auth_sessions.find_one({"_id": key, "expires_at": {"$gt": datetime.now(timezone.utc)}})
            if record and database.auth_users.find_one({"_id": record["email"]}, {"_id": 1}):
                return {"email": record["email"]}
        response.delete_cookie(SESSION_COOKIE, **cookie_options(request))
    return {"email": None}


@router.post("/logout")
def logout(request: Request) -> Response:
    check_session_request(request)
    key = session_key(request)
    if key is not None:
        with auth_database() as database:
            database.auth_sessions.delete_one({"_id": key})
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(SESSION_COOKIE, **cookie_options(request))
    return response
