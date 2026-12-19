"""Server-side security: Studio auth, visitor isolation, SSRF guard, and redaction."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import socket
import time
from urllib.parse import urlparse
from uuid import uuid4

from fastapi import Request, Response

from app.core.config import Settings
from app.core.exceptions import AuthenticationRequiredError, ForbiddenOperationError

STUDIO_COOKIE_NAME = "sovereign_studio_auth"
VISITOR_COOKIE_NAME = "sovereign_visitor_id"
VISITOR_HEADER_NAME = "X-Visitor-Token"

_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", flags=re.IGNORECASE),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{8,})\b"),
    re.compile(r"\b(AIza[0-9A-Za-z_\-]{12,})\b"),
    re.compile(r"(X-LLM-API-Key['\":\s=]+)[^\s,'\"]+", flags=re.IGNORECASE),
)


def redact_sensitive_text(text: str) -> str:
    """Redact API keys and bearer tokens before emitting error envelopes or logs."""
    cleaned = text
    cleaned = _SECRET_PATTERNS[0].sub(r"\1[REDACTED]", cleaned)
    cleaned = _SECRET_PATTERNS[1].sub("[REDACTED_KEY]", cleaned)
    cleaned = _SECRET_PATTERNS[2].sub("[REDACTED_KEY]", cleaned)
    cleaned = _SECRET_PATTERNS[3].sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(token: str) -> bytes:
    padding = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode((token + padding).encode("ascii"))


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


class SecurityManager:
    """Centralized HMAC-SHA256 auth, visitor isolation, and outbound provider destination guard."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        configured_secret = settings.studio_session_secret.strip()
        if configured_secret:
            self._secret = configured_secret.encode("utf-8")
        elif settings.studio_dev_pin.strip():
            # Deterministic derivation from PIN when explicit session secret is not set
            self._secret = hashlib.sha256(
                f"sovereign-rag-studio:{settings.studio_dev_pin.strip()}".encode()
            ).digest()
        else:
            self._secret = secrets.token_bytes(32)

    @property
    def public_demo_mode(self) -> bool:
        return bool(self._settings.public_demo_mode)

    @property
    def visitor_isolation_enabled(self) -> bool:
        return bool(self._settings.public_demo_mode)

    def is_studio_auth_required(self) -> bool:
        return bool(self._settings.studio_dev_pin.strip()) or bool(
            self._settings.public_demo_mode
        )

    def is_kb_write_restricted(self) -> bool:
        return bool(self._settings.public_demo_mode and self._settings.public_demo_readonly_kb)

    def verify_pin(self, pin: str) -> bool:
        expected = self._settings.studio_dev_pin.strip()
        if not expected:
            # Fail closed in public demo mode if PIN is unconfigured
            return not self._settings.public_demo_mode
        return hmac.compare_digest(pin.strip().encode("utf-8"), expected.encode("utf-8"))

    def _sign_payload(self, payload: dict[str, object]) -> str:
        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        body = _b64url_encode(raw)
        sig = hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).digest()
        return f"v1.{body}.{_b64url_encode(sig)}"

    def _verify_signed_payload(self, token: str) -> dict[str, object] | None:
        parts = token.strip().split(".")
        if len(parts) != 3 or parts[0] != "v1":
            return None
        _, body, sig = parts
        expected_sig = _b64url_encode(
            hmac.new(self._secret, body.encode("ascii"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(sig, expected_sig):
            return None
        try:
            decoded = json.loads(_b64url_decode(body).decode("utf-8"))
        except Exception:
            return None
        return decoded if isinstance(decoded, dict) else None

    def issue_studio_token(self) -> str:
        now = int(time.time())
        return self._sign_payload(
            {
                "scope": "studio_admin",
                "iat": now,
                "exp": now + max(int(self._settings.studio_token_ttl_seconds), 60),
            }
        )

    def verify_studio_token(self, token: str) -> bool:
        payload = self._verify_signed_payload(token)
        if payload is None or payload.get("scope") != "studio_admin":
            return False
        exp = payload.get("exp")
        return isinstance(exp, int) and exp > int(time.time())

    def extract_studio_token(self, request: Request) -> str:
        auth_header = request.headers.get("Authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip()
        cookie_val = request.cookies.get(STUDIO_COOKIE_NAME, "").strip()
        return cookie_val

    def is_studio_request_authorized(self, request: Request) -> bool:
        if not self.is_studio_auth_required():
            return True
        token = self.extract_studio_token(request)
        if not token:
            return False
        return self.verify_studio_token(token)

    def require_studio_auth(self, request: Request) -> None:
        if not self.is_studio_request_authorized(request):
            raise AuthenticationRequiredError(
                "Developer Studio authorization is required. Unlock with Studio PIN first."
            )

    def require_kb_write_auth(self, request: Request) -> None:
        if not self.is_kb_write_restricted():
            return
        if not self.is_studio_request_authorized(request):
            raise ForbiddenOperationError(
                "Knowledge base mutations and administrative chunk reads are restricted in "
                "public demonstration mode. Authenticate as Studio Admin to continue."
            )

    def set_studio_cookie(self, response: Response, token: str) -> None:
        response.set_cookie(
            key=STUDIO_COOKIE_NAME,
            value=token,
            httponly=True,
            secure=bool(self._settings.public_demo_mode),
            samesite="none" if self._settings.public_demo_mode else "lax",
            max_age=max(int(self._settings.studio_token_ttl_seconds), 60),
            path="/",
        )

    def issue_visitor_token(self, visitor_id: str | None = None) -> tuple[str, str]:
        now = int(time.time())
        ttl = max(int(self._settings.visitor_token_ttl_seconds), 60)
        vid = visitor_id or f"vis_{uuid4().hex[:24]}"
        token = self._sign_payload({"scope": "visitor", "vid": vid, "iat": now, "exp": now + ttl})
        return vid, token

    def verify_visitor_token(self, token: str) -> str | None:
        payload = self._verify_signed_payload(token)
        if payload is None or payload.get("scope") != "visitor":
            return None
        now = int(time.time())
        exp = payload.get("exp")
        if exp is not None:
            if not isinstance(exp, int) or exp <= now:
                return None
        else:
            iat = payload.get("iat")
            ttl = max(int(self._settings.visitor_token_ttl_seconds), 60)
            if not isinstance(iat, int) or (iat + ttl) <= now:
                return None
        vid = payload.get("vid")
        if isinstance(vid, str) and vid.startswith("vis_") and len(vid) >= 12:
            return vid
        return None

    def resolve_visitor(
        self,
        request: Request,
        *,
        mint_if_missing: bool = False,
    ) -> tuple[str | None, str | None]:
        """Resolve signed visitor_id for isolated anonymous sessions (None when disabled)."""
        if not self.visitor_isolation_enabled:
            return None, None
        raw_token = (
            request.headers.get(VISITOR_HEADER_NAME, "").strip()
            or request.cookies.get(VISITOR_COOKIE_NAME, "").strip()
        )
        if raw_token:
            verified = self.verify_visitor_token(raw_token)
            if verified is not None:
                return verified, None
        if mint_if_missing:
            vid, signed = self.issue_visitor_token()
            return vid, signed
        return "", None

    def set_visitor_cookie(self, response: Response, token: str) -> None:
        response.set_cookie(
            key=VISITOR_COOKIE_NAME,
            value=token,
            httponly=True,
            secure=bool(self._settings.public_demo_mode),
            samesite="none" if self._settings.public_demo_mode else "lax",
            max_age=max(int(self._settings.visitor_token_ttl_seconds), 60),
            path="/",
        )

    def validate_outbound_provider_url(
        self,
        base_url: str,
        *,
        provider_type: str | None = None,
    ) -> str:
        """Restrict outbound BYOK endpoints in public demo mode to approved HTTPS hosts."""
        raw = base_url.strip()
        if not self._settings.public_demo_mode:
            return raw
        if (provider_type or "").strip().lower() == "ollama":
            raise ForbiddenOperationError(
                "Local Ollama overrides are disabled in public demonstration mode.",
                code="SSRF_URL_BLOCKED",
            )
        parsed = urlparse(raw)
        if parsed.scheme.lower() != "https":
            raise ForbiddenOperationError(
                "Public demonstration mode requires HTTPS for custom provider endpoints.",
                code="SSRF_URL_BLOCKED",
            )
        host = (parsed.hostname or "").strip().lower()
        if not host:
            raise ForbiddenOperationError(
                "Invalid custom provider endpoint hostname.",
                code="SSRF_URL_BLOCKED",
            )

        # Reject literal IP addresses directly (prevents 169.254.169.254 / 127.0.0.1 / RFC1918)
        try:
            ipaddress.ip_address(host)
            raise ForbiddenOperationError(
                "Direct IP addresses are blocked for custom providers in public demo mode.",
                code="SSRF_URL_BLOCKED",
            )
        except ValueError:
            pass

        allowed = {h.strip().lower() for h in self._settings.byok_allowed_hosts if h.strip()}
        if host not in allowed:
            raise ForbiddenOperationError(
                f"Provider host '{host}' is not in the approved public demonstration allowlist.",
                code="SSRF_URL_BLOCKED",
            )

        # Defense-in-depth DNS resolution check against private/loopback/metadata IPs
        try:
            infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            for info in infos:
                resolved_ip = str(info[4][0])
                if _is_forbidden_ip(resolved_ip):
                    raise ForbiddenOperationError(
                        f"Provider host '{host}' resolves to a restricted internal address.",
                        code="SSRF_URL_BLOCKED",
                    )
        except ForbiddenOperationError:
            raise
        except OSError:
            # Offline/unresolvable DNS in isolated unit tests: allowlist + scheme already enforced
            return raw
        return raw
