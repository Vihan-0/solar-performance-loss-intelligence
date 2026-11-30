"""
Phase III Connectivity Verification Script — SOLARMAN OpenAPI (Read-Only)
Project: Adaptive Solar Performance & Loss Intelligence

Verifies:
1. Required SOLARMAN environment variables exist (loaded from process env or local `.env`).
2. Authenticated access token acquisition via POST /account/v1.0/token.
3. Read-only plant-list retrieval via POST /station/v1.0/list.
4. Sanitized display of plant names and non-sensitive attributes with masked plant IDs
   and masked device serial numbers.

Security Guarantee:
- Never prints APP_SECRET, passwords, access_token, refresh_token, or raw auth payloads.
"""

from pathlib import Path
import sys
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.solarman_client import (
    REQUIRED_ENV_VARS,
    SolarmanAPIError,
    SolarmanClient,
    SolarmanConfigError,
    SolarmanError,
    load_solarman_config,
    mask_identifier,
    sanitize_station_summary,
)


def run_connection_test(env_path: Optional[Path | str] = None, client: Optional[SolarmanClient] = None) -> int:
    """
    Executes the read-only SOLARMAN OpenAPI connectivity and plant-list check.
    Returns 0 on success, 1 on failure.
    """
    print("=" * 72)
    print("PHASE III: SOLARMAN OPENAPI CONNECTION & PLANT-LIST CHECK (READ-ONLY)")
    print("=" * 72)

    if client is None:
        print("\n[1/3] Checking required environment variables...")
        try:
            config = load_solarman_config(env_path=env_path)
        except SolarmanConfigError as exc:
            print(f"  FAILED (Configuration): {exc}")
            print(f"  Required variables: {', '.join(REQUIRED_ENV_VARS)}")
            return 1

        print(f"  OK: All {len(REQUIRED_ENV_VARS)} required environment variables present.")
        print(f"  Base URL: {config.base_url}")
        print(f"  App ID:   {mask_identifier(config.app_id, visible_tail=3)}")
        client = SolarmanClient(config)
    else:
        print("\n[1/3] Using injected SOLARMAN client...")

    print("\n[2/3] Requesting OAuth2 access token (/account/v1.0/token)...")
    try:
        auth_meta = client.authenticate()
    except SolarmanAPIError as exc:
        print(f"  FAILED (Authentication): {exc}")
        if exc.request_id:
            print(f"  Request ID: {exc.request_id}")
        return 1
    except SolarmanError as exc:
        print(f"  FAILED (Authentication): {exc}")
        return 1

    expires_in = auth_meta.get("expires_in_seconds")
    if expires_in is not None:
        days = expires_in / 86400.0
        print(f"  OK: Access token acquired (type={auth_meta['token_type']}, expires in ~{days:.1f} days).")
    else:
        print(f"  OK: Access token acquired (type={auth_meta['token_type']}).")

    print("\n[3/3] Retrieving personal account plant list (/station/v1.0/list)...")
    try:
        result = client.get_all_plants(page_size=20)
    except SolarmanAPIError as exc:
        print(f"  FAILED (Plant List): {exc}")
        if exc.api_code == "2101023":
            print("  Note: Error 2101023 indicates your App ID may lack permission for `/station/v1.0/list`.")
        if exc.request_id:
            print(f"  Request ID: {exc.request_id}")
        return 1
    except SolarmanError as exc:
        print(f"  FAILED (Plant List): {exc}")
        return 1

    stations = result["stations"]
    print(
        f"  OK: Retrieved {len(stations)} plant(s) "
        f"(API total={result['total']}, pages fetched={result['pages_fetched']})."
    )

    if not stations:
        print("\n  No plants were returned under this account scope.")
    else:
        print("\n--- Sanitized Plant Summary (IDs & Serial Numbers Masked) ---")
        for idx, raw_station in enumerate(stations, start=1):
            info = sanitize_station_summary(raw_station)
            cap = (
                f"{info['installed_capacity_kw']} kW"
                if info["installed_capacity_kw"] is not None
                else "N/A"
            )
            gen = (
                f"{info['generation_power_w']} W"
                if info["generation_power_w"] is not None
                else "N/A"
            )
            print(f"  Plant #{idx}: {info['name']}")
            print(f"    Plant ID (Masked):  {info['plant_id_masked']}")
            print(f"    Network Status:     {info['network_status']}")
            print(f"    Installed Capacity: {cap}")
            print(f"    Current Power:      {gen}")
            if info.get("station_type"):
                print(f"    Station Type:       {info['station_type']}")
            if info.get("timezone"):
                print(f"    Timezone:           {info['timezone']}")
            if info.get("last_update_utc"):
                print(f"    Last Update:        {info['last_update_utc']}")
            if info.get("device_sn_masked"):
                print(f"    Device SN (Masked): {info['device_sn_masked']}")

    print("\n" + "=" * 72)
    print("SUCCESS: SOLARMAN OpenAPI authentication and plant-list retrieval verified.")
    print("=" * 72)
    return 0


def main() -> None:
    sys.exit(run_connection_test())


if __name__ == "__main__":
    main()
