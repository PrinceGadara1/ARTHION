"""
src/auth/__init__.py

Authentication helpers (Step 3.2).
"""

from src.auth.passwords import hash_password, verify_password

__all__ = ["hash_password", "verify_password"]
