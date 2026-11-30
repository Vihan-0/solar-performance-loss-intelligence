"""
Automated Browser Visual & Functional QA for Three-Plant Residential Dashboard
Project: Adaptive Solar Performance & Loss Intelligence (Phase III)

Connects to the live Streamlit instance at http://localhost:8501 via Chrome
DevTools Protocol (CDP), verifies all 3 installations (HOME_001, HOME_002,
HOME_003) and all 6 residential tabs, checks rendered DOM metrics/provenance
badges/Plotly charts for zero errors or stale metrics, and saves PNG screenshots
for visual review.
"""

import asyncio
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
import websockets

sys.stdout.reconfigure(encoding="utf-8")

FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
_MSG_COUNTER = 100


async def send_cdp(ws, method, params=None):
    global _MSG_COUNTER
    _MSG_COUNTER += 1
    msg_id = _MSG_COUNTER
    payload = {"id": msg_id, "method": method}
    if params:
        payload["params"] = params
    await ws.send(json.dumps(payload))
    while True:
        resp = await ws.recv()
        data = json.loads(resp)
        if data.get("id") == msg_id:
            return data.get("result", {})


async def eval_js(ws, expr):
    res = await send_cdp(ws, "Runtime.evaluate", {"expression": expr, "returnByValue": True})
    if "result" in res and "value" in res["result"]:
        return res["result"]["value"]
    return None


async def wait_no_running(ws, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        running = await eval_js(
            ws,
            "Boolean(document.querySelector('[data-testid=\"stStatusWidget\"]') && document.querySelector('[data-testid=\"stStatusWidget\"]').innerText.toLowerCase().includes('running'))",
        )
        if not running:
            await asyncio.sleep(0.9)
            return
        await asyncio.sleep(0.4)


async def take_screenshot(ws, output_path: Path, full_page: bool = False):
    params = {"format": "png"}
    if full_page:
        params["captureBeyondViewport"] = True
    res = await send_cdp(ws, "Page.captureScreenshot", params)
    img_data = base64.b64decode(res["data"])
    output_path.write_bytes(img_data)
    print(f"  [SCREENSHOT] {output_path} ({len(img_data):,} bytes)")


async def click_sidebar_nav(ws, label_substr: str):
    js = f"""
    (() => {{
        const labels = Array.from(document.querySelectorAll('[data-testid="stSidebar"] label'));
        const target = labels.find(l => l.innerText.includes({json.dumps(label_substr)}));
        if (target) {{ target.click(); return target.innerText; }}
        return null;
    }})()
    """
    res = await eval_js(ws, js)
    await wait_no_running(ws)
    await asyncio.sleep(1.5)
    return res


async def cdp_click_point(ws, x: float, y: float):
    await send_cdp(ws, "Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
    await send_cdp(ws, "Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
    await send_cdp(ws, "Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})


async def select_installation(ws, plant_id: str):
    rect = await eval_js(
        ws,
        """
        (() => {
            const sbs = Array.from(document.querySelectorAll('[data-testid="stSelectbox"]'))
                .filter(el => !el.closest('[data-testid="stSidebar"]'));
            if (!sbs.length) return null;
            const box = sbs[0].querySelector('[data-baseweb="select"]') || sbs[0];
            box.scrollIntoView({block: 'center'});
            const r = box.getBoundingClientRect();
            return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
        })()
        """,
    )
    if not rect:
        return False, "NO_SB"
    await cdp_click_point(ws, rect["x"], rect["y"])
    await asyncio.sleep(0.8)

    opt_rect = await eval_js(
        ws,
        f"""
        (() => {{
            const opts = Array.from(document.querySelectorAll('[role="option"], [data-testid="stSelectboxVirtualDropdown"] li, [data-baseweb="popover"] li'));
            const target = opts.find(o => (o.innerText || o.textContent || '').includes({json.dumps(plant_id)}));
            if (!target) return {{ found: false, avail: opts.map(o => (o.innerText || '').trim()) }};
            const r = target.getBoundingClientRect();
            return {{ found: true, text: (target.innerText || '').trim(), x: r.left + r.width / 2, y: r.top + r.height / 2 }};
        }})()
        """,
    )
    if not opt_rect or not opt_rect.get("found"):
        return True, f"NOT_FOUND:{opt_rect}"
    await cdp_click_point(ws, opt_rect["x"], opt_rect["y"])
    await wait_no_running(ws)
    await asyncio.sleep(1.5)
    return True, opt_rect["text"]


async def click_tab(ws, tab_substr: str):
    rect = await eval_js(
        ws,
        f"""
        (() => {{
            const nodes = Array.from(document.querySelectorAll('[role="tab"], [data-baseweb="tab"], [data-testid="stTabs"] button, [data-testid="stTabs"] p'));
            const target = nodes.find(n => (n.innerText || n.textContent || '').includes({json.dumps(tab_substr)}));
            if (!target) {{
                const allTabs = Array.from(document.querySelectorAll('[role="tab"], [data-baseweb="tab"]')).map(x => (x.innerText || '').trim());
                return {{ found: false, avail: allTabs }};
            }}
            const clickable = target.closest('[role="tab"], button') || target;
            clickable.scrollIntoView({{block: 'center'}});
            const r = clickable.getBoundingClientRect();
            return {{ found: true, text: (clickable.innerText || '').trim(), x: r.left + r.width / 2, y: r.top + r.height / 2 }};
        }})()
        """,
    )
    if not rect or not rect.get("found"):
        return f"TABS_NOT_FOUND:{rect}"
    await cdp_click_point(ws, rect["x"], rect["y"])
    await wait_no_running(ws)
    await asyncio.sleep(1.2)
    return rect["text"]


async def check_no_errors(ws, context: str):
    js = """
    (() => {
        const txt = document.body.innerText || "";
        const exceptions = Array.from(document.querySelectorAll('[data-testid="stException"]')).map(e => e.innerText);
        const plots = document.querySelectorAll('.js-plotly-plot').length;
        return { len: txt.length, exceptions: exceptions, plots: plots, text: txt };
    })()
    """
    info = await eval_js(ws, js)
    assert info is not None, f"Failed DOM read at {context}"
    assert not info["exceptions"], f"Streamlit exception at {context}: {info['exceptions']}"
    low = info["text"].lower()
    for bad in ("traceback (most recent call last)", "keyerror:", "typeerror:", "attributeerror:"):
        assert bad not in low, f"Error text '{bad}' found at {context}"
    return info


async def run_qa():
    chrome_proc = None
    port = 9224
    try:
        chrome_dir = tempfile.mkdtemp(prefix="solar_qa_chrome_")
        cmd = [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "--headless=new",
            f"--remote-debugging-port={port}",
            "--remote-debugging-address=127.0.0.1",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={chrome_dir}",
            "--window-size=1440,1080",
            "http://localhost:8501",
        ]
        chrome_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(15):
            await asyncio.sleep(0.8)
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1)
                break
            except Exception:
                pass

        info = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json").read().decode())
        page = next(p for p in info if p["type"] == "page" and "localhost:8501" in p["url"])
        ws_url = page["webSocketDebuggerUrl"]
        print(f"Connected to headless Chrome CDP: {page['title']}")

        async with websockets.connect(ws_url, max_size=25 * 1024 * 1024) as ws:
            await send_cdp(ws, "Page.enable")
            await send_cdp(
                ws,
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 1080, "deviceScaleFactor": 1, "mobile": False},
            )

            # Wait for Streamlit sidebar to render
            for _ in range(25):
                ready = await eval_js(ws, "Boolean(document.querySelector('[data-testid=\"stSidebar\"] label'))")
                if ready:
                    break
                await asyncio.sleep(0.8)

            nav = await click_sidebar_nav(ws, "Residential")
            print(f"Navigated to sidebar view: {nav}")
            assert nav is not None, "Could not find Residential sidebar item"

            # Verify honest provenance badges (zero misleading live indicators)
            dom = await check_no_errors(ws, "Residential initial load")
            txt = dom["text"]
            for badge in (
                "HISTORICAL PORTAL EXPORT (NOT LIVE API)",
                "OPEN-METEO ERA5 REANALYSIS",
                "EXPECTED GENERATION (NOT FORECAST)",
                "SOLARMAN API · OPTIONAL / OFFLINE",
            ):
                assert badge in txt, f"Missing honest provenance badge: {badge}"
            print("Verified all 4 honest provenance badges present; zero live-data claims.")

            # Expected KPI assertions per plant
            plant_checks = {
                "HOME_001": ["5.0 kWp", "5.0 kW AC", "182", "3,495", "3.70", "0.318", "0.852", "23"],
                "HOME_002": ["3.0 kWp", "Unknown", "184", "2,245", "3.12", "0.197", "0.844", "16"],
                "HOME_003": [
                    "3.0 kWp",
                    "Unknown",
                    "Representative Shared Grid Point",
                    "167",
                    "1,988",
                    "2.74",
                    "0.279",
                    "0.749",
                    "254",
                ],
            }

            tab_substrs = [
                "Three-Plant Portfolio",
                "Generation, Weather & Shortfall",
                "Temporal & Leave-One-Plant-Out ML",
                "Real Event Investigation",
                "Data Quality, Gaps & Reconciliation",
                "Detailed 7-Day Electrical Telemetry",
            ]

            # Also verify no stale 1-home 59-day sidebar metrics appear anywhere!
            for stale in ("8,524 Rows (59 Days)", "Sep 1 – Oct 29, 2026", "Test R² 0.868"):
                assert stale not in txt, f"STALE METRIC FOUND in UI: {stale}"
            print("Verified zero stale 1-home 59-day metrics in sidebar/main UI.")

            for pid, expected_tokens in plant_checks.items():
                opened, picked = await select_installation(ws, pid)
                print(f"\n=== Inspecting {pid} (opened={opened}, picked='{picked}') ===")
                dom_p = await check_no_errors(ws, f"{pid} header")
                for tok in expected_tokens:
                    assert tok in dom_p["text"], f"Expected token '{tok}' not found on screen for {pid}"
                print(f"  Verified all {len(expected_tokens)} KPI/spec tokens for {pid} (plots={dom_p['plots']}).")

                for tidx, tsub in enumerate(tab_substrs, start=1):
                    t_clicked = await click_tab(ws, tsub)
                    assert t_clicked is not None and not str(t_clicked).startswith("TABS_NOT_FOUND:"), f"Tab '{tsub}' not found for {pid}: {t_clicked}"
                    t_dom = await check_no_errors(ws, f"{pid} Tab {tidx} ({tsub})")
                    print(f"  Tab {tidx} [{t_clicked}]: OK (0 errors, plots={t_dom['plots']})")

                    # Extra Tab 4 verification: exact 533 mutually exclusive sum
                    if tidx == 4:
                        for tok533 in ("533 / 533", "483", "34", "11", "5"):
                            assert tok533 in t_dom["text"], f"Missing 533 accounting token '{tok533}' in Tab 4"

                    # Capture targeted high-resolution screenshots
                    if pid == "HOME_001" and tidx == 1:
                        await eval_js(ws, "window.scrollTo(0, 0)")
                        await asyncio.sleep(0.4)
                        await take_screenshot(ws, FIG_DIR / "residential_qa_1_portfolio_home1.png")
                    elif pid == "HOME_002" and tidx == 2:
                        await eval_js(ws, "window.scrollTo(0, 320)")
                        await asyncio.sleep(0.4)
                        await take_screenshot(ws, FIG_DIR / "residential_qa_2_home2_generation.png")
                    elif pid == "HOME_003" and tidx == 3:
                        await eval_js(ws, "window.scrollTo(0, 260)")
                        await asyncio.sleep(0.4)
                        await take_screenshot(ws, FIG_DIR / "residential_qa_3_home3_ml_lopo.png")
                    elif pid == "HOME_001" and tidx == 4:
                        await eval_js(ws, "window.scrollTo(0, 340)")
                        await asyncio.sleep(0.4)
                        await take_screenshot(ws, FIG_DIR / "residential_qa_4_events_533.png")
                    elif pid == "HOME_001" and tidx == 5:
                        await eval_js(ws, "window.scrollTo(0, 340)")
                        await asyncio.sleep(0.4)
                        await take_screenshot(ws, FIG_DIR / "residential_qa_5_data_quality.png")
                    elif pid == "HOME_001" and tidx == 6:
                        await eval_js(ws, "window.scrollTo(0, 340)")
                        await asyncio.sleep(0.4)
                        await take_screenshot(ws, FIG_DIR / "residential_qa_6_electrical_csv.png")

            print("\nALL 3 INSTALLATIONS x 6 TABS (18 LIVE BROWSER STATES) PASSED VISUAL & DOM QA!")
    finally:
        if chrome_proc is not None:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except Exception:
                chrome_proc.kill()


if __name__ == "__main__":
    asyncio.run(run_qa())
