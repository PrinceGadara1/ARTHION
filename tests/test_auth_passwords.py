"""
tests/test_auth_passwords.py

Offline unit tests for bcrypt password hashing (Step 3.2-S0).
"""

import pytest

from config import settings
from src.auth.passwords import hash_password, verify_password


def test_hash_differs_from_plaintext():
    plain = "s3cr3t-passw0rd!"
    hashed = hash_password(plain)
    assert isinstance(hashed, str)
    assert hashed != plain
    assert hashed.startswith(("$2a$", "$2b$", "$2y$"))


def test_verify_password_ok_and_fail():
    plain = "correct-horse-battery-staple"
    hashed = hash_password(plain)
    assert verify_password(plain, hashed) is True
    assert verify_password("wrong-password", hashed) is False
    assert verify_password(plain, "not-a-valid-hash") is False


def test_same_password_hashes_differently():
    plain = "repeated-password"
    h1 = hash_password(plain)
    h2 = hash_password(plain)
    assert h1 != h2
    assert verify_password(plain, h1) is True
    assert verify_password(plain, h2) is True


def test_password_over_72_bytes_rejected():
    pw_72 = "a" * 72
    pw_73 = "a" * 73
    hashed_72 = hash_password(pw_72)
    assert verify_password(pw_72, hashed_72) is True

    with pytest.raises(ValueError, match="72 bytes"):
        hash_password(pw_73)

    with pytest.raises(ValueError, match="72 bytes"):
        verify_password(pw_73, hashed_72)

    # Multi-byte UTF-8: 19 four-byte chars = 76 bytes, even though len(str) == 19
    pw_utf8_76 = "🔐" * 19
    assert len(pw_utf8_76) < 72
    assert len(pw_utf8_76.encode("utf-8")) > 72
    with pytest.raises(ValueError, match="72 bytes"):
        hash_password(pw_utf8_76)


def test_bcrypt_rounds_at_least_12():
    assert settings.BCRYPT_ROUNDS >= 12
    hashed = hash_password("check-work-factor")
    cost = int(hashed.split("$")[2])
    assert cost >= 12
