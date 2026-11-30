from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from pydantic import BaseModel, Field

from verbatim.corpus import project_root

Role = Literal["admin", "user", "viewer"]

PERMISSIONS: dict[str, set[Role]] = {
    "ask": {"admin", "user", "viewer"},
    "documents": {"admin", "user", "viewer"},
    "upload": {"admin", "user"},
    "speech": {"admin", "user"},
    "corpora": {"admin"},
}


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class AuthUser(BaseModel):
    username: str
    role: Role
    permissions: list[str] = Field(default_factory=list)
    token_id: str | None = None


def _secret() -> str:
    secret = os.environ.get("VERBATIM_SECRET")
    if secret:
        return secret
    # Stable per-machine fallback for local dev only.
    path = _auth_dir() / "secret.key"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    value = secrets.token_urlsafe(48)
    path.write_text(value, encoding="utf-8")
    return value


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(_secret(), salt="verbatim-auth-v2")


def _auth_dir() -> Path:
    path = project_root() / "data" / "auth"
    path.mkdir(parents=True, exist_ok=True)
    return path


def users_path() -> Path:
    return _auth_dir() / "users.json"


def revoked_path() -> Path:
    return _auth_dir() / "revoked.json"


def hash_password(password: str, salt: str | None = None) -> str:
    salt_bytes = (salt or secrets.token_hex(16)).encode("utf-8")
    if salt is None:
        salt = salt_bytes.decode("utf-8")
    else:
        salt_bytes = salt.encode("utf-8")
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        200_000,
    ).hex()
    return f"pbkdf2_sha256$200000${salt}${digest}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt, digest = encoded.split("$", 3)
    except ValueError:
        return False
    if algorithm != "pbkdf2_sha256":
        return False
    candidate = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        int(iterations),
    ).hex()
    return hmac.compare_digest(candidate, digest)


def permissions_for(role: Role) -> list[str]:
    return sorted(name for name, roles in PERMISSIONS.items() if role in roles)


def _default_users() -> list[dict]:
    admin_user = os.environ.get("VERBATIM_USERNAME", "admin")
    admin_pass = os.environ.get("VERBATIM_PASSWORD", "admin123")
    analyst_user = os.environ.get("VERBATIM_VIEWER_USERNAME", "viewer")
    analyst_pass = os.environ.get("VERBATIM_VIEWER_PASSWORD", "viewer123")
    # Keep the old demo credentials working as a user role.
    legacy_user = "verbatim"
    legacy_pass = "verbatim"
    return [
        {
            "username": admin_user,
            "password_hash": hash_password(admin_pass),
            "role": "admin",
        },
        {
            "username": analyst_user,
            "password_hash": hash_password(analyst_pass),
            "role": "viewer",
        },
        {
            "username": legacy_user,
            "password_hash": hash_password(legacy_pass),
            "role": "user",
        },
    ]


def ensure_users_file() -> list[dict]:
    path = users_path()
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    users = _default_users()
    # Deduplicate usernames if env overrides collide.
    unique: dict[str, dict] = {}
    for user in users:
        unique[user["username"]] = user
    users = list(unique.values())
    path.write_text(json.dumps(users, indent=2), encoding="utf-8")
    return users


@lru_cache(maxsize=1)
def load_users() -> dict[str, dict]:
    users = ensure_users_file()
    return {user["username"]: user for user in users}


def reload_users() -> None:
    load_users.cache_clear()
    load_users()


def _load_revoked() -> set[str]:
    path = revoked_path()
    if not path.exists():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    return set(payload.get("token_ids", []))


def _save_revoked(token_ids: set[str]) -> None:
    revoked_path().write_text(
        json.dumps({"token_ids": sorted(token_ids)}, indent=2),
        encoding="utf-8",
    )


def issue_token(username: str, role: Role) -> tuple[str, str]:
    token_id = uuid.uuid4().hex
    payload = {
        "sub": username,
        "role": role,
        "jti": token_id,
        "iat": datetime.now(timezone.utc).isoformat(),
    }
    return _serializer().dumps(payload), token_id


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def verify_token(token: str, max_age: int = 60 * 60 * 12) -> AuthUser:
    try:
        payload = _serializer().loads(token, max_age=max_age)
    except SignatureExpired as exc:
        raise _unauthorized("Session expired. Sign in again.") from exc
    except BadSignature as exc:
        raise _unauthorized("Invalid session.") from exc

    username = payload.get("sub") or payload.get("username")
    role = payload.get("role", "viewer")
    token_id = payload.get("jti")
    if not username or role not in {"admin", "user", "viewer"}:
        raise _unauthorized("Invalid session.")
    if token_id and token_id in _load_revoked():
        raise _unauthorized("Session revoked. Sign in again.")
    users = load_users()
    if username not in users:
        raise _unauthorized("User no longer exists.")
    stored_role = users[username].get("role", role)
    if stored_role not in {"admin", "user", "viewer"}:
        stored_role = "viewer"
    return AuthUser(
        username=username,
        role=stored_role,  # type: ignore[arg-type]
        permissions=permissions_for(stored_role),  # type: ignore[arg-type]
        token_id=token_id,
    )


def login(username: str, password: str) -> dict:
    users = load_users()
    record = users.get(username)
    if record is None or not verify_password(password, record["password_hash"]):
        # Constant-ish work even on missing users.
        verify_password(password, hash_password("invalid", salt="0" * 32))
        raise _unauthorized("Invalid username or password")
    role = record.get("role", "viewer")
    if role not in {"admin", "user", "viewer"}:
        role = "viewer"
    token, token_id = issue_token(username, role)
    user = AuthUser(
        username=username,
        role=role,  # type: ignore[arg-type]
        permissions=permissions_for(role),  # type: ignore[arg-type]
        token_id=token_id,
    )
    return {
        "token": token,
        "token_type": "bearer",
        "expires_in": 60 * 60 * 12,
        "user": user.model_dump(),
    }


def logout(user: AuthUser) -> dict:
    if user.token_id:
        revoked = _load_revoked()
        revoked.add(user.token_id)
        _save_revoked(revoked)
    return {"status": "logged_out", "username": user.username}


_bearer = HTTPBearer(auto_error=False)


def require_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> AuthUser:
    if credentials is None or not credentials.credentials:
        raise _unauthorized("Not authenticated")
    return verify_token(credentials.credentials)


def require_permission(permission: str):
    allowed = PERMISSIONS.get(permission)
    if not allowed:
        raise RuntimeError(f"Unknown permission: {permission}")

    def dependency(user: Annotated[AuthUser, Depends(require_user)]) -> AuthUser:
        if user.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Missing permission '{permission}' for role '{user.role}'",
            )
        return user

    return dependency
