"""
Phase III Unit Tests: SOLARMAN OpenAPI v1.0 Client & Connection Script
Project: Adaptive Solar Performance & Loss Intelligence

All HTTP calls are strictly mocked — zero live network requests and zero real
credentials are used. Verifies:
- Environment variable validation, `.env` parsing, and plaintext-password rejection
- `.env.example` presence & placeholder hygiene
- Token acquisition contract (URL, query params, JSON body, lowercase SHA-256, no orgId)
- Safe error handling (invalid credentials, HTTP errors, network errors, non-JSON)
- Zero secret/token leakage in reprs, error messages, return values, and CLI stdout
- Official `/station/v1.0/list` contract, bearer header, and multi-page pagination
- Identifier masking for plant IDs and device serial numbers
"""

import hashlib
from pathlib import Path
from unittest.mock import MagicMock
import pytest
import requests

from scripts.test_solarman_connection import run_connection_test
from src.solarman_client import (
    REQUIRED_ENV_VARS,
    SolarmanAPIError,
    SolarmanClient,
    SolarmanConfig,
    SolarmanConfigError,
    SolarmanError,
    load_dotenv_file,
    load_solarman_config,
    mask_identifier,
    sanitize_station_summary,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FAKE_SHA256 = hashlib.sha256(b"dummy_test_password_never_real").hexdigest()
FAKE_APP_ID = "1234567890123456"
FAKE_APP_SECRET = "super_secret_app_secret_999"
FAKE_EMAIL = "owner.test@example.com"
FAKE_ACCESS_TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.FAKE_TOKEN_PAYLOAD.SIG"
FAKE_REFRESH_TOKEN = "FAKE_REFRESH_TOKEN_VALUE_888"


def _make_config() -> SolarmanConfig:
    return SolarmanConfig(
        base_url="https://globalapi.solarmanpv.com",
        app_id=FAKE_APP_ID,
        app_secret=FAKE_APP_SECRET,
        email=FAKE_EMAIL,
        password_sha256=FAKE_SHA256,
    )


def _mock_response(status_code: int = 200, json_data=None, json_raises: bool = False) -> MagicMock:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    if json_raises:
        resp.json.side_effect = ValueError("No JSON object could be decoded")
    else:
        resp.json.return_value = json_data
    return resp


# -----------------------------------------------------------------------------
# 1. Configuration, `.env` Loading & Placeholder Hygiene
# -----------------------------------------------------------------------------
def test_env_example_exists_with_all_placeholders():
    env_example = REPO_ROOT / ".env.example"
    assert env_example.exists(), ".env.example must exist in repository root."
    parsed = load_dotenv_file(env_example)
    for var in REQUIRED_ENV_VARS:
        assert var in parsed, f"{var} missing from .env.example"
        assert parsed[var], f"{var} placeholder should be non-empty"
    assert parsed["SOLARMAN_BASE_URL"] == "https://globalapi.solarmanpv.com"
    # Ensure placeholder SHA256 is not an accidental real 64-hex hash
    assert len(parsed["SOLARMAN_PASSWORD_SHA256"]) != 64 or not all(
        c in "0123456789abcdefABCDEF" for c in parsed["SOLARMAN_PASSWORD_SHA256"]
    )


def test_missing_configuration_raises_clear_error(tmp_path):
    empty_env = tmp_path / ".env"
    empty_env.write_text("# empty\n", encoding="utf-8")

    with pytest.raises(SolarmanConfigError) as exc_info:
        load_solarman_config(env_path=empty_env, environ={})

    msg = str(exc_info.value)
    for var in REQUIRED_ENV_VARS:
        assert var in msg


def test_plaintext_password_rejected_without_echoing_secret(tmp_path):
    bad_env = tmp_path / ".env"
    plaintext = "MyPlaintextSecretPass123!"
    bad_env.write_text(
        f"SOLARMAN_BASE_URL=https://globalapi.solarmanpv.com\n"
        f"SOLARMAN_APP_ID={FAKE_APP_ID}\n"
        f"SOLARMAN_APP_SECRET={FAKE_APP_SECRET}\n"
        f"SOLARMAN_EMAIL={FAKE_EMAIL}\n"
        f"SOLARMAN_PASSWORD_SHA256={plaintext}\n",
        encoding="utf-8",
    )

    with pytest.raises(SolarmanConfigError) as exc_info:
        load_solarman_config(env_path=bad_env, environ={})

    assert "64-character" in str(exc_info.value)
    assert plaintext not in str(exc_info.value)
    assert FAKE_APP_SECRET not in str(exc_info.value)


def test_load_config_normalizes_sha256_lowercase_and_redacts_repr(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        f'SOLARMAN_BASE_URL="https://globalapi.solarmanpv.com/"\n'
        f"SOLARMAN_APP_ID={FAKE_APP_ID}\n"
        f"SOLARMAN_APP_SECRET={FAKE_APP_SECRET}\n"
        f"SOLARMAN_EMAIL={FAKE_EMAIL}\n"
        f"SOLARMAN_PASSWORD_SHA256={FAKE_SHA256.upper()}\n",
        encoding="utf-8",
    )

    cfg = load_solarman_config(env_path=env_file, environ={})
    assert cfg.base_url == "https://globalapi.solarmanpv.com"
    assert cfg.password_sha256 == FAKE_SHA256.lower()

    # Repr must redact secrets
    cfg_repr = repr(cfg)
    assert FAKE_APP_SECRET not in cfg_repr
    assert FAKE_SHA256 not in cfg_repr
    assert FAKE_EMAIL not in cfg_repr
    assert FAKE_APP_ID not in cfg_repr
    assert "[REDACTED]" in cfg_repr


# -----------------------------------------------------------------------------
# 2. Token Acquisition & Safe Error Handling
# -----------------------------------------------------------------------------
def test_authenticate_official_contract_and_no_token_leakage():
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response(
        200,
        {
            "code": None,
            "msg": None,
            "success": True,
            "requestId": "req-auth-001",
            "access_token": FAKE_ACCESS_TOKEN,
            "token_type": "bearer",
            "refresh_token": FAKE_REFRESH_TOKEN,
            "expires_in": 5183999,
        },
    )

    client = SolarmanClient(_make_config(), session=session, timeout_seconds=10.0)
    auth_meta = client.authenticate()

    assert client.is_authenticated is True
    assert auth_meta["authenticated"] is True
    assert auth_meta["token_type"] == "bearer"
    assert auth_meta["expires_in_seconds"] == 5183999
    # Tokens must NEVER be returned in metadata or repr
    assert "access_token" not in auth_meta
    assert "refresh_token" not in auth_meta
    assert FAKE_ACCESS_TOKEN not in repr(client)
    assert FAKE_APP_SECRET not in repr(client)

    # Verify exact official SOLARMAN OpenAPI token request structure
    session.post.assert_called_once()
    call_args, call_kwargs = session.post.call_args
    assert call_args[0] == "https://globalapi.solarmanpv.com/account/v1.0/token"
    assert call_kwargs["params"] == {"appId": FAKE_APP_ID, "language": "en"}
    assert call_kwargs["headers"] == {"Content-Type": "application/json"}
    assert call_kwargs["json"] == {
        "appSecret": FAKE_APP_SECRET,
        "email": FAKE_EMAIL,
        "password": FAKE_SHA256,
    }
    assert "orgId" not in call_kwargs["json"]


def test_authenticate_invalid_credentials_sanitizes_error():
    session = MagicMock(spec=requests.Session)
    # Even if remote API echoes secret in error msg, client must scrub it
    session.post.return_value = _mock_response(
        200,
        {
            "code": "2101025",
            "msg": f"auth failed for secret {FAKE_APP_SECRET} and hash {FAKE_SHA256}",
            "success": False,
            "requestId": "req-auth-bad",
        },
    )

    client = SolarmanClient(_make_config(), session=session)
    with pytest.raises(SolarmanAPIError) as exc_info:
        client.authenticate()

    err = exc_info.value
    assert err.api_code == "2101025"
    assert err.request_id == "req-auth-bad"
    assert FAKE_APP_SECRET not in str(err)
    assert FAKE_SHA256 not in str(err)
    assert "[REDACTED]" in str(err)
    assert client.is_authenticated is False


@pytest.mark.parametrize("status_code", [401, 403, 500, 503])
def test_http_errors_raise_sanitized_api_error(status_code):
    session = MagicMock(spec=requests.Session)
    session.post.return_value = _mock_response(
        status_code,
        {"code": "2101023", "msg": "Access denied", "success": False, "requestId": "req-http"},
    )

    client = SolarmanClient(_make_config(), session=session)
    with pytest.raises(SolarmanAPIError) as exc_info:
        client.authenticate()

    assert exc_info.value.http_status == status_code
    assert f"HTTP {status_code}" in str(exc_info.value)
    assert FAKE_APP_SECRET not in str(exc_info.value)


def test_network_timeout_and_non_json_error_handling():
    session = MagicMock(spec=requests.Session)
    session.post.side_effect = requests.Timeout("timed out")
    client = SolarmanClient(_make_config(), session=session)

    with pytest.raises(SolarmanAPIError) as exc_info:
        client.authenticate()
    assert "Timeout" in str(exc_info.value)
    assert FAKE_APP_SECRET not in str(exc_info.value)

    session.post.side_effect = None
    session.post.return_value = _mock_response(502, json_raises=True)
    with pytest.raises(SolarmanAPIError) as exc_info2:
        client.authenticate()
    assert "HTTP 502" in str(exc_info2.value)
    assert "non-JSON" in str(exc_info2.value)


# -----------------------------------------------------------------------------
# 3. Plant List Retrieval & Pagination (`/station/v1.0/list`)
# -----------------------------------------------------------------------------
def test_get_plant_list_requires_authentication():
    client = SolarmanClient(_make_config(), session=MagicMock(spec=requests.Session))
    with pytest.raises(SolarmanError):
        client.get_plant_list()


def test_get_all_plants_paginates_and_matches_official_contract():
    session = MagicMock(spec=requests.Session)
    session.post.side_effect = [
        _mock_response(
            200,
            {
                "success": True,
                "code": None,
                "msg": None,
                "access_token": FAKE_ACCESS_TOKEN,
                "token_type": "bearer",
                "expires_in": 5183999,
            },
        ),
        _mock_response(
            200,
            {
                "success": True,
                "code": None,
                "msg": None,
                "total": 3,
                "stationList": [
                    {"id": 60123456, "name": "Home Rooftop 5kW", "installedCapacity": 5.0, "networkStatus": "NORMAL"},
                    {"id": 60123457, "name": "Garage Array", "installedCapacity": 2.5, "networkStatus": "ALL_OFFLINE"},
                ],
            },
        ),
        _mock_response(
            200,
            {
                "success": True,
                "code": None,
                "msg": None,
                "total": 3,
                "stationList": [
                    {"id": 60123458, "name": "Guest Annex", "installedCapacity": 3.0, "networkStatus": "NORMAL"},
                ],
            },
        ),
    ]

    client = SolarmanClient(_make_config(), session=session)
    client.authenticate()
    res = client.get_all_plants(page_size=2)

    assert res["total"] == 3
    assert res["pages_fetched"] == 2
    assert len(res["stations"]) == 3

    # Verify exact station list endpoint, headers, and pagination bodies
    _, page1_kwargs = session.post.call_args_list[1]
    assert session.post.call_args_list[1][0][0] == "https://globalapi.solarmanpv.com/station/v1.0/list"
    assert page1_kwargs["params"] == {"language": "en"}
    assert page1_kwargs["headers"]["Authorization"] == f"bearer {FAKE_ACCESS_TOKEN}"
    assert page1_kwargs["headers"]["Content-Type"] == "application/json"
    assert page1_kwargs["json"] == {"page": 1, "size": 2}

    _, page2_kwargs = session.post.call_args_list[2]
    assert page2_kwargs["json"] == {"page": 2, "size": 2}


def test_plant_list_permission_denied_error():
    session = MagicMock(spec=requests.Session)
    session.post.side_effect = [
        _mock_response(200, {"success": True, "access_token": FAKE_ACCESS_TOKEN, "token_type": "bearer"}),
        _mock_response(200, {"success": False, "code": "2101023", "msg": "Access denied", "requestId": "req-perm"}),
    ]

    client = SolarmanClient(_make_config(), session=session)
    client.authenticate()
    with pytest.raises(SolarmanAPIError) as exc_info:
        client.get_plant_list()

    assert exc_info.value.api_code == "2101023"
    assert FAKE_ACCESS_TOKEN not in str(exc_info.value)


# -----------------------------------------------------------------------------
# 4. Masking, Station Sanitization & Connection Test Script
# -----------------------------------------------------------------------------
def test_mask_identifier_and_sanitize_station_summary():
    assert mask_identifier("60123456") == "*****456"
    assert mask_identifier("SN987654321") == "********321"
    assert mask_identifier("895") == "***"

    raw_station = {
        "id": 60987654,
        "name": "Havells 5kW Rooftop",
        "installedCapacity": 5.0,
        "generationPower": 3210.0,
        "networkStatus": "NORMAL",
        "locationLat": 12.9716,
        "locationLon": 77.5946,
        "locationAddress": "123 Private Street, Bengaluru",
        "deviceSn": "HAV5KW99887766",
        "lastUpdateTime": 1700000000,
    }
    summary = sanitize_station_summary(raw_station)
    assert summary["plant_id_masked"] == "*****654"
    assert summary["device_sn_masked"] == "***********766"
    assert summary["name"] == "Havells 5kW Rooftop"
    assert summary["installed_capacity_kw"] == 5.0
    # Sensitive raw fields must never appear
    rendered = str(summary)
    assert "60987654" not in rendered
    assert "HAV5KW99887766" not in rendered
    assert "123 Private Street" not in rendered
    assert "12.9716" not in rendered


def test_connection_script_masks_all_secrets_and_ids(capsys):
    session = MagicMock(spec=requests.Session)
    session.post.side_effect = [
        _mock_response(
            200,
            {
                "success": True,
                "access_token": FAKE_ACCESS_TOKEN,
                "refresh_token": FAKE_REFRESH_TOKEN,
                "token_type": "bearer",
                "expires_in": 5184000,
            },
        ),
        _mock_response(
            200,
            {
                "success": True,
                "total": 1,
                "stationList": [
                    {
                        "id": 60987654,
                        "name": "My Havells 5kW Rooftop",
                        "installedCapacity": 5.0,
                        "generationPower": 2450.0,
                        "networkStatus": "NORMAL",
                        "deviceSn": "HAV5KW99887766",
                        "locationAddress": "42 Secret Home Address",
                        "lastUpdateTime": 1700000000,
                    }
                ],
            },
        ),
    ]

    client = SolarmanClient(_make_config(), session=session)
    exit_code = run_connection_test(client=client)
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "SUCCESS" in captured
    assert "My Havells 5kW Rooftop" in captured
    assert "*****654" in captured
    assert "***********766" in captured

    # Zero sensitive leakage in terminal output
    for forbidden in (
        FAKE_APP_SECRET,
        FAKE_SHA256,
        FAKE_EMAIL,
        FAKE_ACCESS_TOKEN,
        FAKE_REFRESH_TOKEN,
        "60987654",
        "HAV5KW99887766",
        "42 Secret Home Address",
    ):
        assert forbidden not in captured
