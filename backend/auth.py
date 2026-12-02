"""
Lightweight password hashing (PBKDF2-SHA256), stateless HMAC-SHA256 session tokens,
and Clerk RS256 JWKS + Backend API session verification for Google / OAuth logins.
Works seamlessly offline (SQLite) and online (Neon Postgres + Clerk).
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, Dict, List, Optional

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

SESSION_COOKIE_NAME = "scholargraph_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600  # 7 days
_EPHEMERAL_SECRET = secrets.token_urlsafe(32)
_JWKS_CACHE: Dict[str, Any] = {"fapi": None, "keys": [], "fetched_at": 0.0}


def _get_auth_secret() -> bytes:
    secret = (os.getenv("AUTH_SECRET") or "").strip()
    if not secret or secret.startswith("your_") or secret.startswith("change_"):
        # Stable process-local fallback for unconfigured local dev
        secret = _EPHEMERAL_SECRET
    return secret.encode("utf-8")


def hash_password(password: str) -> str:
    """Hashes a plaintext password with a random 16-byte salt using PBKDF2-SHA256."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against stored PBKDF2-SHA256 hash."""
    try:
        algo, salt_hex, hash_hex = (stored_hash or "").split("$", 2)
        if algo != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        candidate = hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"), salt, 200_000)
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


def create_session_token(user_id: int, email: str, ttl_seconds: int = SESSION_TTL_SECONDS) -> str:
    """Creates a URL-safe HMAC-SHA256 signed session payload."""
    payload = {
        "uid": int(user_id),
        "email": email,
        "exp": int(time.time()) + int(ttl_seconds),
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_get_auth_secret(), b64_payload.encode("ascii"), hashlib.sha256).digest()
    b64_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{b64_payload}.{b64_sig}"


def verify_session_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Verifies signature and expiration, returning session claims or None."""
    if not token or "." not in token:
        return None
    try:
        b64_payload, b64_sig = token.split(".", 1)
        expected_sig = hmac.new(_get_auth_secret(), b64_payload.encode("ascii"), hashlib.sha256).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(b64_sig, expected_b64):
            return None
        padded = b64_payload + "=" * (-len(b64_payload) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


# ==========================================
# CLERK OAUTH / GOOGLE SIGN-IN VERIFICATION
# ==========================================

def _b64url_decode(val: str) -> bytes:
    padded = val + "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def get_clerk_publishable_key() -> str:
    pk = (
        os.getenv("CLERK_PUBLISHABLE_KEY")
        or os.getenv("NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY")
        or ""
    ).strip()
    if pk.startswith("pk_test_") or pk.startswith("pk_live_"):
        return pk
    return ""


def get_clerk_secret_key() -> str:
    sk = (os.getenv("CLERK_SECRET_KEY") or "").strip()
    if sk.startswith("sk_test_") or sk.startswith("sk_live_"):
        return sk
    return ""


def get_clerk_frontend_api(pk: Optional[str] = None) -> Optional[str]:
    key = pk if pk is not None else get_clerk_publishable_key()
    if not key or key.count("_") < 2:
        return None
    try:
        raw = base64.b64decode(key.split("_", 2)[2] + "===").decode("utf-8", errors="ignore")
        domain = raw.rstrip("$").strip()
        return domain if "." in domain else None
    except Exception:
        return None


def _get_clerk_jwks(fapi: str, force_refresh: bool = False) -> List[Dict[str, Any]]:
    now = time.time()
    if (
        not force_refresh
        and _JWKS_CACHE["fapi"] == fapi
        and _JWKS_CACHE["keys"]
        and (now - _JWKS_CACHE["fetched_at"] < 600)
    ):
        return _JWKS_CACHE["keys"]

    resp = httpx.get(f"https://{fapi}/.well-known/jwks.json", timeout=8.0)
    resp.raise_for_status()
    keys = resp.json().get("keys", [])
    _JWKS_CACHE.update({"fapi": fapi, "keys": keys, "fetched_at": now})
    return keys


def verify_clerk_session_token(token: str) -> Dict[str, Any]:
    """Verifies a Clerk RS256 JWT against the instance JWKS endpoint and returns its claims."""
    fapi = get_clerk_frontend_api()
    if not fapi:
        raise ValueError("Clerk publishable key is not configured.")
    if not token or token.count(".") != 2:
        raise ValueError("Malformed Clerk session token.")

    h_b64, p_b64, s_b64 = token.split(".", 2)
    header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
    claims = json.loads(_b64url_decode(p_b64).decode("utf-8"))

    if header.get("alg") != "RS256":
        raise ValueError("Unsupported Clerk JWT signing algorithm.")

    kid = header.get("kid")
    keys = _get_clerk_jwks(fapi)
    jwk = next((k for k in keys if not kid or k.get("kid") == kid), None)
    if jwk is None:
        keys = _get_clerk_jwks(fapi, force_refresh=True)
        jwk = next((k for k in keys if not kid or k.get("kid") == kid), None)
    if not jwk:
        raise ValueError("Unable to match Clerk signing key.")

    n_int = int.from_bytes(_b64url_decode(jwk["n"]), "big")
    e_int = int.from_bytes(_b64url_decode(jwk["e"]), "big")
    public_key = rsa.RSAPublicNumbers(e_int, n_int).public_key()

    try:
        public_key.verify(
            _b64url_decode(s_b64),
            f"{h_b64}.{p_b64}".encode("ascii"),
            padding.PKCS1v15(),
            hashes.SHA256(),
        )
    except InvalidSignature as exc:
        raise ValueError("Invalid Clerk session signature.") from exc

    now = int(time.time())
    if int(claims.get("exp", 0)) + 15 < now:
        raise ValueError("Clerk session token has expired.")
    if claims.get("nbf") and int(claims["nbf"]) - 15 > now:
        raise ValueError("Clerk session token is not valid yet.")
    expected_iss = f"https://{fapi}"
    if claims.get("iss") and claims["iss"] != expected_iss:
        raise ValueError("Clerk token issuer mismatch.")
    if not claims.get("sub"):
        raise ValueError("Clerk token missing subject user ID.")

    return claims


def fetch_clerk_user_profile(clerk_user_id: str) -> Dict[str, Any]:
    """Fetches canonical email, full name, and OAuth provider metadata from Clerk Backend API."""
    sk = get_clerk_secret_key()
    if not sk:
        raise ValueError("CLERK_SECRET_KEY is not configured.")

    resp = httpx.get(
        f"https://api.clerk.com/v1/users/{clerk_user_id}",
        headers={"Authorization": f"Bearer {sk}"},
        timeout=8.0,
    )
    resp.raise_for_status()
    u = resp.json()

    primary_id = u.get("primary_email_address_id")
    email_objs = u.get("email_addresses") or []
    chosen_email = None
    for item in email_objs:
        if item.get("id") == primary_id:
            chosen_email = item.get("email_address")
            break
    if not chosen_email and email_objs:
        chosen_email = email_objs[0].get("email_address")
    if not chosen_email:
        raise ValueError("No email address associated with Clerk account.")

    first = (u.get("first_name") or "").strip()
    last = (u.get("last_name") or "").strip()
    full_name = f"{first} {last}".strip() or (u.get("username") or "").strip() or chosen_email.split("@")[0]

    providers = [acc.get("provider", "") for acc in (u.get("external_accounts") or []) if isinstance(acc, dict)]
    auth_provider = "Google OAuth" if any("google" in p.lower() for p in providers) else "Clerk Auth"

    return {
        "email": chosen_email.strip().lower(),
        "full_name": full_name[:60],
        "auth_provider": auth_provider,
        "image_url": u.get("image_url") or "",
    }
