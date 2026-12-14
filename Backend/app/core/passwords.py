import hashlib
import re
import secrets


def normalize_email(value: str) -> str:
    email = value.strip().lower()
    if len(email) > 254 or not re.fullmatch(r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+", email):
        raise ValueError("Enter a valid email address.")
    return email


def validate_password(value: str, minimum: int = 1) -> None:
    if not minimum <= len(value) <= 256 or any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError(f"Enter a password with {minimum} to 256 characters.")


def password_hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024**2, dklen=32)


def new_account(email: str, password: str) -> dict:
    email = normalize_email(email)
    validate_password(password, minimum=app)
    salt = secrets.token_bytes(16)
    return {"_id": email, "salt": salt, "password_hash": password_hash(password, salt)}
