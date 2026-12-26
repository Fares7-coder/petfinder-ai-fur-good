"""Capture Media-Gallery / video screenshots of the running Streamlit app.

Starts the app on a scratch port, drives it with Playwright (system Edge
fallback), walks the judged flows (score weak profile -> Pro unlock ->
donate), and saves PNGs to docs/screenshots/.
Run: python scripts/capture_screenshots.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
PORT = 8771
BASE = f"http://localhost:{PORT}"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def start_server() -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
         "--server.port", str(PORT), "--server.headless", "true"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            if requests.get(BASE, timeout=2).status_code == 200:
                return proc
        except Exception:
            time.sleep(1)
    raise RuntimeError("Streamlit did not start")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    server = start_server()
    try:
        with sync_playwright() as pw:
            # Prefer the already-installed Edge (no browser download needed).
            try:
                browser = pw.chromium.launch(headless=True, executable_path=EDGE)
            except Exception:
                browser = pw.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 950})
            page.goto(BASE, wait_until="networkidle", timeout=90000)
            page.wait_for_timeout(4000)
            page.screenshot(path=str(OUT / "01_home.png"))

            # --- Booster: weak profile -> scored -> Pro unlocked ---
            page.get_by_text("Boost my pet", exact=True).first.click()
            page.wait_for_timeout(3500)
            page.screenshot(path=str(OUT / "02_booster_form.png"))
            # weaken the listing to match the video script (Rocky-style)
            for flag in ["Eyes", "Face", "Near"]:
                try:
                    page.get_by_label(flag, exact=True).uncheck(force=True, timeout=3000)
                except Exception:
                    pass
            try:
                page.get_by_label("Blur", exact=True).check(force=True, timeout=3000)
            except Exception:
                pass
            page.locator("textarea").last.fill("Found near a market. Looking for a home.")
            page.get_by_role("button", name="Score this profile").click()
            page.wait_for_timeout(4000)
            page.get_by_text("Top fixes first (free)", exact=True).scroll_into_view_if_needed()
            page.wait_for_timeout(1200)
            page.screenshot(path=str(OUT / "03_booster_scored.png"))
            # Pro unlock with the demo shelter code
            try:
                page.get_by_label("Shelter / rescuer code", exact=False).fill("SHELTER2027")
                page.get_by_role("button", name="Apply code").click()
                page.wait_for_timeout(3500)
                page.get_by_text("every fix ranked", exact=False).first.scroll_into_view_if_needed(timeout=8000)
                page.wait_for_timeout(1000)
                page.screenshot(path=str(OUT / "04_booster_pro.png"))
            except Exception as exc:
                print("Pro step skipped:", exc)

            # --- Sponsor: donate (sandbox) ---
            page.get_by_text("Sponsor a pet", exact=True).first.click()
            page.wait_for_timeout(3000)
            try:
                page.get_by_role("button", name="Donate now - simulated checkout").click()
                page.wait_for_timeout(3500)
                page.get_by_text("Donation recorded in this demo session", exact=False).scroll_into_view_if_needed()
                page.wait_for_timeout(1000)
            except Exception as exc:
                print("Donate step skipped:", exc)
            page.screenshot(path=str(OUT / "05_sponsor.png"))

            # --- Community + Dashboard ---
            page.get_by_text("Community actions", exact=True).first.click()
            page.wait_for_timeout(3000)
            page.screenshot(path=str(OUT / "06_community.png"))
            page.get_by_text("Dashboard and costs", exact=True).first.click()
            page.wait_for_timeout(3000)
            page.screenshot(path=str(OUT / "07_dashboard.png"))
            browser.close()
    finally:
        server.terminate()
    print("Screenshots in", OUT)
    for f in sorted(OUT.glob("*.png")):
        print(" ", f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
