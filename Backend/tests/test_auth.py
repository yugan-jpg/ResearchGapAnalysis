from datetime import datetime, timedelta, timezone
from hashlib import sha256

import mongomock
import pytest
from fastapi.testclient import TestClient
from pymongo.errors import ServerSelectionTimeoutError

from app.api.routes import auth
from app.core.config import get_settings
from app.core.passwords import new_account
from app.main import app


EMAIL = "reader@example.test"
PASSWORD = "fixture-password-2026"
AUTH = f"{get_settings().api_prefix}/auth"


@pytest.fixture
def database(monkeypatch):
    database = mongomock.MongoClient().test
    database.auth_users.insert_one(new_account(EMAIL, PASSWORD))
    monkeypatch.setattr(auth, "get_database", lambda: database)
    return database


def test_account_session_is_hashed_scoped_and_revoked(database):
    client = TestClient(app, base_url="http://localhost")
    origin = {"Origin": get_settings().frontend_url}
    assert client.get(f"{AUTH}/session").json() == {"email": None}
    logged_in = client.post(f"{AUTH}/login", headers=origin, json={"email": EMAIL.upper(), "password": PASSWORD})
    assert logged_in.status_code == 200
    assert logged_in.json() == {"email": EMAIL}
    assert logged_in.headers["access-control-allow-credentials"] == "true"
    cookie = logged_in.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and f"Path={AUTH}" in cookie
    assert "Max-Age" not in cookie
    token = client.cookies[auth.SESSION_COOKIE]
    digest = sha256(token.encode()).hexdigest()
    assert database.auth_sessions.find_one({"_id": digest})["email"] == EMAIL
    assert database.auth_sessions.find_one({"_id": token}) is None
    assert "password" not in database.auth_users.find_one({"_id": EMAIL})
    session = client.get(f"{AUTH}/session", headers=origin)
    assert session.json() == {"email": EMAIL}
    assert session.headers["cache-control"] == "no-store"
    before_logout = client.post(f"{AUTH}/logout", headers=origin)
    assert before_logout.status_code == 204
    assert auth.SESSION_COOKIE not in client.cookies
    assert database.auth_sessions.count_documents({}) == 0
    assert client.get(f"{AUTH}/session", headers={"Cookie": f"{auth.SESSION_COOKIE}={token}"}).json() == {"email": None}


def test_invalid_credentials_do_not_disclose_account_or_password(database):
    client = TestClient(app, base_url="http://localhost")
    incorrect = client.post(f"{AUTH}/login", json={"email": EMAIL, "password": "wrong-password"})
    unknown = client.post(f"{AUTH}/login", json={"email": "unknown@example.test", "password": PASSWORD})
    malformed = client.post(f"{AUTH}/login", content=f'{{"password":"{PASSWORD}"', headers={"Content-Type": "application/json"})
    assert incorrect.status_code == unknown.status_code == 401
    assert incorrect.json() == unknown.json()
    assert malformed.status_code == 422 and PASSWORD not in malformed.text
    assert database.auth_sessions.count_documents({}) == 0


def test_expiry_and_origin_check_do_not_allow_session_reuse(database):
    client = TestClient(app, base_url="https://demo.example.test")
    logged_in = client.post(f"{AUTH}/login", json={"email": EMAIL, "password": PASSWORD})
    assert "Secure" in logged_in.headers["set-cookie"]
    rejected = client.post(f"{AUTH}/logout", headers={"Origin": "https://other.example.test"})
    assert rejected.status_code == 403
    assert client.get(f"{AUTH}/session").json() == {"email": EMAIL}
    database.auth_sessions.update_one({}, {"$set": {"expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}})
    assert client.get(f"{AUTH}/session").json() == {"email": None}
    assert auth.SESSION_COOKIE not in client.cookies


def test_account_database_failure_keeps_guest_entry_available(monkeypatch):
    def unavailable():
        raise ServerSelectionTimeoutError("driver diagnostic to redact")

    monkeypatch.setattr(auth, "get_database", unavailable)
    client = TestClient(app, base_url="http://localhost")
    assert client.get(f"{AUTH}/session").json() == {"email": None}
    failure = client.post(f"{AUTH}/login", json={"email": EMAIL, "password": PASSWORD})
    assert failure.status_code == 503
    assert "driver diagnostic" not in failure.text
