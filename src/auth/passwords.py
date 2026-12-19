"""
src/auth/passwords.py

Bcrypt password hashing and verification (Step 3.2).
"""

from __future__ import annotations

import bcrypt

from config import settings

MAX_PASSWORD_BYTES = 72


def _encode_password(password: str) -> bytes:
    """UTF-8 encode a password and reject values longer than 72 bytes."""
    if not isinstance(password, str):
        raise TypeError("password must be a str")
    pw_bytes = password.encode("utf-8")
    if len(pw_bytes) > MAX_PASSWORD_BYTES:
        raise ValueError(f"password exceeds maximum length of {MAX_PASSWORD_BYTES} bytes")
    return pw_bytes


def hash_password(password: str) -> str:
    """Hash a plaintext password with bcrypt at settings.BCRYPT_ROUNDS."""
    pw_bytes = _encode_password(password)
    salt = bcrypt.gensalt(rounds=settings.BCRYPT_ROUNDS)
    return bcrypt.hashpw(pw_bytes, salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash string."""
    pw_bytes = _encode_password(password)
    if not isinstance(password_hash, str) or not password_hash:
        return False
    try:
        return bcrypt.checkpw(pw_bytes, password_hash.encode("utf-8"))
    except ValueError:
        return False
