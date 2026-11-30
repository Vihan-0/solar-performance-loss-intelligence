"""
SOLARMAN OpenAPI v1.0 Read-Only Client (Phase III Residential Integration)
Project: Adaptive Solar Performance & Loss Intelligence

Implements authenticated token acquisition and read-only power station (plant)
list retrieval for a personal SOLARMAN Smart account via the official
SOLARMAN OpenAPI v1.0 REST specification:
- Token endpoint:      POST {base_url}/account/v1.0/token?appId={appId}&language=en
- Plant list endpoint: POST {base_url}/station/v1.0/list?language=en

Security & Privacy Guarantees:
- Reads credentials strictly from environment variables (or local gitignored `.env`).
- Never logs, prints, or embeds APP_SECRET, plaintext/hashed password,
  access_token, refresh_token, or complete auth payloads in errors or reprs.
- Validates that SOLARMAN_PASSWORD_SHA256 is a 64-char hex digest (normalized to lowercase).
- Personal SOLARMAN Smart accounts do NOT pass `orgId`.
- Provides identifier masking helpers for plant IDs and device serial numbers.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence
import requests

DEFAULT_BASE_URL = "https://globalapi.solarmanpv.com"
DEFAULT_LANGUAGE = "en"
DEFAULT_TIMEOUT_SECONDS = 15.0

REQUIRED_ENV_VARS: Sequence[str] = (
    "SOLARMAN_BASE_URL",
    "SOLARMAN_APP_ID",
    "SOLARMAN_APP_SECRET",
    "SOLARMAN_EMAIL",
    "SOLARMAN_PASSWORD_SHA256",
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# Common SOLARMAN OpenAPI v1.0 error codes for helpful sanitized hints
SOLARMAN_ERROR_HINTS: Dict[str, str] = {
    "2101002": "Rate limit exceeded (client executed too frequently).",
    "2101003": "Client is forbidden (App ID or IP restricted).",
    "2101005": "Required request parameter missing.",
    "2101006": "Invalid request parameter format.",
    "2101009": "App ID or API access is locked.",
    "2101010": "App ID API call quota / allowance exhausted.",
    "2101017": "Authorization bearer token missing.",
    "2101018": "App ID query parameter not found.",
    "2101019": "Authorization token is invalid or expired.",
    "2101020": "Invalid orgId for this account scope.",
    "2101021": "Invalid App ID.",
    "2101022": "Business rule error (resource may not belong to this account).",
    "2101023": "Access denied (endpoint permission not enabled for this App ID).",
    "2101024": "Requested resource not found.",
    "2101025": "Authentication failed (check email, lowercase SHA-256 password, or appSecret).",
    "2101028": "Account user invalid or inactive.",
    "2101031": "Plant / station not found under this account.",
    "3201001": "SOLARMAN API service temporarily unavailable.",
    "3501004": "SOLARMAN internal remote RPC exception.",
}


class SolarmanError(Exception):
    """Base exception for SOLARMAN OpenAPI client failures."""


class SolarmanConfigError(SolarmanError):
    """Raised when required SOLARMAN environment variables are missing or invalid."""


class SolarmanAPIError(SolarmanError):
    """
    Raised when the SOLARMAN OpenAPI returns an HTTP, transport, or API error.
    Stores only sanitized metadata (never secrets, tokens, or raw auth payloads).
    """

    def __init__(
        self,
        message: str,
        *,
        http_status: Optional[int] = None,
        api_code: Optional[str] = None,
        api_message: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> None:
        self.http_status = http_status
        self.api_code = str(api_code) if api_code is not None else None
        self.api_message = api_message
        self.request_id = request_id
        super().__init__(message)


@dataclass(frozen=True, repr=False)
class SolarmanConfig:
    """
    Immutable configuration container for SOLARMAN OpenAPI credentials.
    Custom `__repr__` redacts all sensitive fields so tracebacks and logs
    cannot accidentally expose secrets.
    """

    base_url: str
    app_id: str
    app_secret: str
    email: str
    password_sha256: str
    language: str = DEFAULT_LANGUAGE

    def __repr__(self) -> str:
        return (
            f"SolarmanConfig(base_url={self.base_url!r}, "
            f"app_id={mask_identifier(self.app_id)!r}, "
            f"app_secret='[REDACTED]', "
            f"email='[REDACTED]', "
            f"password_sha256='[REDACTED]', "
            f"language={self.language!r})"
        )


def mask_identifier(value: Any, visible_tail: int = 3) -> str:
    """
    Masks sensitive identifiers (plant IDs, app IDs, device serial numbers),
    leaving at most `visible_tail` trailing characters visible when length permits.
    """
    if value is None:
        return "[NONE]"
    text = str(value).strip()
    if not text:
        return "[EMPTY]"
    if len(text) <= visible_tail + 1:
        return "*" * len(text)
    return ("*" * (len(text) - visible_tail)) + text[-visible_tail:]


def load_dotenv_file(env_path: Path | str) -> Dict[str, str]:
    """
    Parses a local `.env` file without third-party dependencies.
    Does not log or print any values. Returns a dictionary of parsed KEY -> VALUE pairs.
    """
    path = Path(env_path)
    parsed: Dict[str, str] = {}
    if not path.exists() or not path.is_file():
        return parsed

    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            # Strip matching surrounding single or double quotes
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            parsed[key] = val

    return parsed


def load_solarman_config(
    env_path: Optional[Path | str] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> SolarmanConfig:
    """
    Loads and validates required SOLARMAN OpenAPI configuration from process
    environment variables with fallback to a local `.env` file.

    Process environment variables take precedence over `.env` entries.
    Never logs or echoes secret values in error messages.
    """
    source_env: Dict[str, str] = {}
    if env_path is not None:
        source_env.update(load_dotenv_file(env_path))
    else:
        default_env = Path(__file__).resolve().parent.parent / ".env"
        if default_env.exists():
            source_env.update(load_dotenv_file(default_env))

    proc_env = os.environ if environ is None else environ
    for var in REQUIRED_ENV_VARS:
        if var in proc_env and str(proc_env[var]).strip() != "":
            source_env[var] = str(proc_env[var]).strip()

    missing = [var for var in REQUIRED_ENV_VARS if not source_env.get(var, "").strip()]
    if missing:
        raise SolarmanConfigError(
            f"Missing required SOLARMAN environment variable(s): {', '.join(missing)}. "
            "Configure them in your local gitignored `.env` file (see `.env.example`)."
        )

    base_url = source_env["SOLARMAN_BASE_URL"].strip().rstrip("/")
    if not (base_url.startswith("https://") or base_url.startswith("http://")):
        raise SolarmanConfigError(
            "SOLARMAN_BASE_URL must start with 'https://' (e.g., https://globalapi.solarmanpv.com)."
        )

    password_hash = source_env["SOLARMAN_PASSWORD_SHA256"].strip()
    if not _SHA256_HEX_RE.match(password_hash):
        raise SolarmanConfigError(
            "SOLARMAN_PASSWORD_SHA256 must be a 64-character hexadecimal SHA-256 digest "
            "(lowercase hex). Do not store or pass a plaintext password."
        )

    return SolarmanConfig(
        base_url=base_url,
        app_id=source_env["SOLARMAN_APP_ID"].strip(),
        app_secret=source_env["SOLARMAN_APP_SECRET"].strip(),
        email=source_env["SOLARMAN_EMAIL"].strip(),
        password_sha256=password_hash.lower(),
        language=DEFAULT_LANGUAGE,
    )


def sanitize_station_summary(station: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Extracts safe, non-sensitive display metadata from a SOLARMAN station record.
    Masks plant IDs and any device serial numbers; excludes GPS coordinates and
    street addresses to uphold residential privacy.
    """
    raw_id = station.get("id")
    last_update_raw = station.get("lastUpdateTime")
    last_update_utc: Optional[str] = None
    if isinstance(last_update_raw, (int, float)) and last_update_raw > 0:
        # SOLARMAN timestamps may arrive in seconds or milliseconds
        ts_sec = last_update_raw / 1000.0 if last_update_raw > 1e11 else float(last_update_raw)
        try:
            last_update_utc = datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )
        except (OverflowError, OSError, ValueError):
            last_update_utc = None

    summary: Dict[str, Any] = {
        "plant_id_masked": mask_identifier(raw_id, visible_tail=3),
        "name": str(station.get("name") or "Unnamed Plant"),
        "installed_capacity_kw": station.get("installedCapacity"),
        "generation_power_w": station.get("generationPower"),
        "network_status": station.get("networkStatus") or "UNKNOWN",
        "station_type": station.get("type"),
        "grid_interconnection_type": station.get("gridInterconnectionType"),
        "timezone": station.get("regionTimezone"),
        "last_update_utc": last_update_utc,
    }

    # If any nested device serial numbers are ever present, expose only masked form
    for sn_key in ("deviceSn", "sn", "serialNumber"):
        if sn_key in station and station[sn_key] is not None:
            summary["device_sn_masked"] = mask_identifier(station[sn_key], visible_tail=3)

    return summary


class SolarmanClient:
    """
    Secure, read-only SOLARMAN OpenAPI v1.0 client for personal accounts.

    Handles:
    1. OAuth2 access token acquisition via `POST /account/v1.0/token`.
    2. Paginated plant list retrieval via `POST /station/v1.0/list`.
    """

    TOKEN_PATH = "/account/v1.0/token"
    STATION_LIST_PATH = "/station/v1.0/list"

    def __init__(
        self,
        config: SolarmanConfig,
        *,
        session: Optional[requests.Session] = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self._config = config
        self._session = session if session is not None else requests.Session()
        self._timeout = float(timeout_seconds)
        self._access_token: Optional[str] = None
        self._token_type: str = "bearer"
        self._token_expires_in: Optional[int] = None

    def __repr__(self) -> str:
        return (
            f"SolarmanClient(base_url={self._config.base_url!r}, "
            f"authenticated={self.is_authenticated})"
        )

    @property
    def is_authenticated(self) -> bool:
        return bool(self._access_token)

    def _scrub_text(self, text: Optional[str]) -> str:
        """Removes any accidental occurrences of secrets or tokens from error messages."""
        if not text:
            return ""
        cleaned = str(text)
        sensitive_values = [
            self._config.app_secret,
            self._config.password_sha256,
            self._config.email,
            self._access_token,
        ]
        for secret in sensitive_values:
            if secret and secret in cleaned:
                cleaned = cleaned.replace(secret, "[REDACTED]")
        return cleaned

    def _parse_json_or_raise(self, response: requests.Response, operation: str) -> Dict[str, Any]:
        """Safely parses JSON response without logging raw auth payloads."""
        status = response.status_code
        try:
            payload = response.json()
        except ValueError as exc:
            raise SolarmanAPIError(
                f"SOLARMAN {operation} failed: HTTP {status} with non-JSON response.",
                http_status=status,
            ) from exc

        if not isinstance(payload, dict):
            raise SolarmanAPIError(
                f"SOLARMAN {operation} failed: HTTP {status} returned unexpected payload type.",
                http_status=status,
            )

        if status >= 400:
            code = payload.get("code")
            msg = self._scrub_text(payload.get("msg") or payload.get("error_description") or payload.get("error"))
            req_id = payload.get("requestId")
            hint = SOLARMAN_ERROR_HINTS.get(str(code), "") if code is not None else ""
            parts = [f"SOLARMAN {operation} failed with HTTP {status}"]
            if code is not None:
                parts.append(f"code={code}")
            if msg:
                parts.append(f"msg='{msg}'")
            if hint:
                parts.append(f"hint='{hint}'")
            raise SolarmanAPIError(
                " | ".join(parts),
                http_status=status,
                api_code=str(code) if code is not None else None,
                api_message=msg or None,
                request_id=str(req_id) if req_id is not None else None,
            )

        return payload

    def _raise_for_api_failure(self, payload: Dict[str, Any], operation: str, http_status: int) -> None:
        """Raises sanitized SolarmanAPIError when SOLARMAN returns `success: false`."""
        success = payload.get("success")
        code = payload.get("code")
        # Official SOLARMAN OpenAPI marks success=True (with code=None or "1000000")
        if success is False or (code is not None and str(code) not in ("", "0", "1000000")):
            msg = self._scrub_text(payload.get("msg"))
            req_id = payload.get("requestId")
            hint = SOLARMAN_ERROR_HINTS.get(str(code), "") if code is not None else ""
            parts = [f"SOLARMAN {operation} rejected by API"]
            if code is not None:
                parts.append(f"code={code}")
            if msg:
                parts.append(f"msg='{msg}'")
            if hint:
                parts.append(f"hint='{hint}'")
            raise SolarmanAPIError(
                " | ".join(parts),
                http_status=http_status,
                api_code=str(code) if code is not None else None,
                api_message=msg or None,
                request_id=str(req_id) if req_id is not None else None,
            )

    def authenticate(self) -> Dict[str, Any]:
        """
        Acquires an OAuth2 bearer access token from SOLARMAN OpenAPI v1.0.

        Endpoint:
            POST {base_url}/account/v1.0/token?appId={app_id}&language=en
        Body (personal SOLARMAN Smart account — no `orgId`):
            {"appSecret": ..., "email": ..., "password": <lowercase sha256>}

        Returns
        -------
        Dict[str, Any]
            Sanitized token status metadata (never includes access_token or refresh_token).
        """
        url = f"{self._config.base_url}{self.TOKEN_PATH}"
        params = {
            "appId": self._config.app_id,
            "language": self._config.language,
        }
        headers = {
            "Content-Type": "application/json",
        }
        # Personal SOLARMAN Smart account: intentionally omit orgId
        body = {
            "appSecret": self._config.app_secret,
            "email": self._config.email,
            "password": self._config.password_sha256,
        }

        try:
            response = self._session.post(
                url,
                params=params,
                headers=headers,
                json=body,
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            safe_err = self._scrub_text(type(exc).__name__)
            raise SolarmanAPIError(
                f"SOLARMAN authentication network error ({safe_err}). Check network connectivity and SOLARMAN_BASE_URL."
            ) from exc

        payload = self._parse_json_or_raise(response, operation="authentication")
        self._raise_for_api_failure(payload, operation="authentication", http_status=response.status_code)

        token = payload.get("access_token")
        if not token or not isinstance(token, str):
            raise SolarmanAPIError(
                "SOLARMAN authentication succeeded structurally but did not return an access token.",
                http_status=response.status_code,
                request_id=str(payload.get("requestId")) if payload.get("requestId") else None,
            )

        self._access_token = token.strip()
        raw_type = payload.get("token_type")
        self._token_type = str(raw_type).strip().lower() if raw_type else "bearer"
        expires_raw = payload.get("expires_in")
        try:
            self._token_expires_in = int(expires_raw) if expires_raw is not None else None
        except (TypeError, ValueError):
            self._token_expires_in = None

        # Never return raw access_token or refresh_token to callers/logs
        return {
            "authenticated": True,
            "token_type": self._token_type,
            "expires_in_seconds": self._token_expires_in,
            "request_id": payload.get("requestId"),
        }

    def get_plant_list(self, page: int = 1, size: int = 20) -> Dict[str, Any]:
        """
        Retrieves a single page of power stations (plants) under the personal account.

        Official SOLARMAN OpenAPI v1.0 endpoint:
            POST {base_url}/station/v1.0/list?language=en
        Headers:
            Authorization: bearer <access_token>
            Content-Type: application/json
        Body:
            {"page": <page>, "size": <size>}
        """
        if not self._access_token:
            raise SolarmanError("Client is not authenticated. Call authenticate() before get_plant_list().")
        if page < 1 or size < 1:
            raise ValueError("Pagination parameters `page` and `size` must be >= 1.")

        url = f"{self._config.base_url}{self.STATION_LIST_PATH}"
        params = {"language": self._config.language}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"{self._token_type} {self._access_token}",
        }
        body = {
            "page": int(page),
            "size": int(size),
        }

        try:
            response = self._session.post(
                url,
                params=params,
                headers=headers,
                json=body,
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            safe_err = self._scrub_text(type(exc).__name__)
            raise SolarmanAPIError(
                f"SOLARMAN plant-list request network error ({safe_err})."
            ) from exc

        payload = self._parse_json_or_raise(response, operation="plant-list retrieval")
        self._raise_for_api_failure(
            payload, operation="plant-list retrieval", http_status=response.status_code
        )

        stations = payload.get("stationList")
        if stations is None:
            stations = []
        if not isinstance(stations, list):
            raise SolarmanAPIError(
                "SOLARMAN plant-list response contained a non-list `stationList` field.",
                http_status=response.status_code,
                request_id=str(payload.get("requestId")) if payload.get("requestId") else None,
            )

        total_raw = payload.get("total", len(stations))
        try:
            total = int(total_raw)
        except (TypeError, ValueError):
            total = len(stations)

        return {
            "total": total,
            "page": int(page),
            "size": int(size),
            "request_id": payload.get("requestId"),
            "stations": stations,
        }

    def get_all_plants(self, page_size: int = 20, max_pages: int = 20) -> Dict[str, Any]:
        """
        Paginates through `/station/v1.0/list` to retrieve all plants accessible
        to the authenticated personal account (bounded by `max_pages`).
        """
        if page_size < 1 or max_pages < 1:
            raise ValueError("`page_size` and `max_pages` must be >= 1.")

        collected: List[Dict[str, Any]] = []
        total_reported = 0
        pages_fetched = 0

        for page_num in range(1, max_pages + 1):
            page_result = self.get_plant_list(page=page_num, size=page_size)
            pages_fetched += 1
            total_reported = page_result["total"]
            batch = page_result["stations"]
            collected.extend(batch)

            if not batch or len(collected) >= total_reported or len(batch) < page_size:
                break

        return {
            "total": total_reported,
            "pages_fetched": pages_fetched,
            "stations": collected,
        }
