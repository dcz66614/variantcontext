#!/usr/bin/env python3
"""P055-T010: Capture E2E screenshots for VC-A, VC-B, VC-D flows.

Starts a headless Streamlit server on 127.0.0.1:8598, drives the UI with
Playwright Chromium, waits for status text, and writes PNG evidence files
under evidence/screenshots/. The server is terminated on exit.
"""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOST = "127.0.0.1"
PORT = 8598
BASE_URL = f"http://{HOST}:{PORT}"
HEALTH_URL = f"{BASE_URL}/_stcore/health"
APP_PATH = "src/variantcontext/ui/app.py"
EVIDENCE_DIR = Path("evidence/screenshots")

UI_TIMEOUT_MS = 30_000
STATUS_TIMEOUT_MS = 60_000
MIN_SCREENSHOT_BYTES = 10 * 1024

# (flow name, exact example button name, accepted status texts, output filename,
#  texts that must all be rendered before the screenshot is taken)
FLOWS = [
    (
        "VC-A stable",
        "Example A",
        ("PANEL_STABLE",),
        "vc_a_stable.png",
        (
            "PANEL_STABLE",
            "Selected panel",
            "panel reduction rate",
            "Thresholds and measured values",
            "Rank heatmap",
            "Variant metrics",
            "Train panel frontier",
            "Top-K comparison",
            "Exports",
        ),
    ),
    (
        "VC-B unstable",
        "Example B",
        ("NO_COMPACT_PANEL", "NO_STABLE_PANEL"),
        "vc_b_unstable.png",
        (
            "Selected panel",
            "Thresholds and measured values",
            "Failure witnesses",
            "Exports",
        ),
    ),
    (
        "VC-D invalid",
        "Example D",
        ("INVALID_INPUT",),
        "vc_d_invalid.png",
        ("INVALID_INPUT", "ERR_"),
    ),
]

EXPAND_SCROLL_JS = """
() => {
  const expand = (el) => {
    el.style.overflow = 'visible';
    el.style.overflowY = 'visible';
    el.style.overflowX = 'visible';
    el.style.height = 'auto';
    el.style.maxHeight = 'none';
  };
  document.querySelectorAll('*').forEach((el) => {
    const style = getComputedStyle(el);
    if (['auto', 'scroll'].includes(style.overflowY) ||
        ['auto', 'scroll'].includes(style.overflowX)) {
      expand(el);
    }
  });
  const main = document.querySelector('[data-testid="stMain"]');
  if (main) { expand(main); }
  const appView = document.querySelector('[data-testid="stAppViewContainer"]');
  if (appView) { expand(appView); }
  window.scrollTo(0, 0);
}
"""


def check_playwright():
    """Return sync_playwright context manager or exit with clear error."""
    try:
        from playwright.sync_api import sync_playwright

        return sync_playwright
    except ImportError:
        print(
            "ERROR: playwright is not installed.\n"
            "Install with:\n"
            "  pip install playwright\n"
            "  playwright install chromium",
            file=sys.stderr,
        )
        sys.exit(2)


def wait_for_server(url, timeout=30.0, poll=0.5):
    """Poll health endpoint until it responds or timeout elapses."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(poll)
    return False


def is_locator_visible(locator):
    """Return True if any element matched by the locator is visible."""
    try:
        count = locator.count()
    except Exception:
        return False

    for index in range(count):
        try:
            if locator.nth(index).is_visible():
                return True
        except Exception:
            continue
    return False


def wait_for_any_status(page, expected_texts, timeout_ms=STATUS_TIMEOUT_MS):
    """Wait up to timeout_ms for one of the expected status texts."""
    deadline = time.monotonic() + timeout_ms / 1000.0

    while True:
        for text in expected_texts:
            if is_locator_visible(page.get_by_text(text, exact=False)):
                return text

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        page.wait_for_timeout(min(250, max(1, int(remaining * 1000))))

    raise TimeoutError(
        "Timed out waiting for one of status texts: " + ", ".join(expected_texts)
    )


def click_exact_button(page, name, timeout_ms=UI_TIMEOUT_MS):
    """Click a Streamlit button by its exact accessible role name."""
    button = page.get_by_role("button", name=name, exact=True).first
    button.wait_for(state="visible", timeout=timeout_ms)
    button.click()


def reset_session(page):
    """Reset app state between flows via Clear session, or reload as fallback."""
    clear_button = page.get_by_role("button", name="Clear session", exact=True).first
    try:
        clear_button.wait_for(state="visible", timeout=3_000)
        clear_button.click(timeout=UI_TIMEOUT_MS)
        page.wait_for_timeout(500)
    except Exception:
        page.reload(wait_until="domcontentloaded", timeout=UI_TIMEOUT_MS)
        page.wait_for_timeout(1_000)


def wait_for_all_texts(page, required_texts, timeout_ms=STATUS_TIMEOUT_MS):
    """Wait until every required text is rendered; fail loudly otherwise."""
    deadline = time.monotonic() + timeout_ms / 1000.0
    missing = list(required_texts)
    while True:
        missing = [
            text
            for text in required_texts
            if not is_locator_visible(page.get_by_text(text, exact=False))
        ]
        if not missing:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        page.wait_for_timeout(min(250, max(1, int(remaining * 1000))))
    raise TimeoutError(
        "Timed out waiting for required screenshot content: " + ", ".join(missing)
    )


def capture_flow(
    page, label, load_button_name, expected_texts, screenshot_path, required_texts
):
    """Click the named example, run analysis, wait for full content, screenshot."""
    print(f"[INFO] Capturing {label}: clicking '{load_button_name}' ...")

    click_exact_button(page, load_button_name)

    # Give Streamlit a moment to process the button callback.
    page.wait_for_timeout(500)

    click_exact_button(page, "Run analysis")

    matched_status = wait_for_any_status(page, expected_texts, STATUS_TIMEOUT_MS)
    print(f"[INFO] {label}: status text '{matched_status}' detected")

    # The full result (panel, thresholds, charts, witnesses, exports) must be
    # rendered before capture; status text alone is not sufficient evidence.
    wait_for_all_texts(page, required_texts, STATUS_TIMEOUT_MS)
    print(f"[INFO] {label}: all required content rendered")

    # Let Plotly finish drawing, then grow the viewport and expand
    # Streamlit's inner scroll container so the full-page screenshot is
    # not clipped at the fold. Streamlit sizes its app container to the
    # viewport, so a tall viewport is what actually exposes the content.
    page.wait_for_timeout(2_000)
    page.set_viewport_size({"width": 1600, "height": 7000})
    page.wait_for_timeout(2_000)
    page.evaluate(EXPAND_SCROLL_JS)
    page.wait_for_timeout(1_000)

    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(screenshot_path), full_page=True)

    size = screenshot_path.stat().st_size
    print(f"[OK] {label}: {screenshot_path} ({size} bytes)")


def png_dimensions(path):
    """Return (width, height) from the PNG IHDR chunk, or (0, 0)."""
    import struct

    try:
        header = path.read_bytes()[:24]
        if header[:8] != b"\x89PNG\r\n\x1a\n":
            return (0, 0)
        width, height = struct.unpack(">II", header[16:24])
        return (width, height)
    except Exception:
        return (0, 0)


def validate_evidence():
    """Validate screenshots exist, are large, and are not viewport-clipped."""
    ok = True
    print("[INFO] Evidence files:")

    for _, _, _, filename, _required in FLOWS:
        path = EVIDENCE_DIR / filename
        exists = path.is_file()
        size = path.stat().st_size if exists else 0
        width, height = png_dimensions(path) if exists else (0, 0)
        print(f"  {path} ({size} bytes, {width}x{height})")

        if not exists:
            print(f"ERROR: missing screenshot: {path}", file=sys.stderr)
            ok = False
        elif size <= MIN_SCREENSHOT_BYTES:
            print(
                f"ERROR: screenshot too small: {path} "
                f"({size} bytes <= {MIN_SCREENSHOT_BYTES} bytes)",
                file=sys.stderr,
            )
            ok = False
        elif height <= 2000:
            print(
                f"ERROR: screenshot appears clipped: {path} height {height}px",
                file=sys.stderr,
            )
            ok = False

    return ok


def main():
    # Check playwright availability BEFORE starting the server.
    sync_playwright = check_playwright()

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    # Remove stale evidence so validation cannot pass with old screenshots.
    for _, _, _, filename, _required in FLOWS:
        path = EVIDENCE_DIR / filename
        if path.exists():
            path.unlink()

    server_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        APP_PATH,
        "--server.address",
        HOST,
        "--server.port",
        str(PORT),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]

    print(f"[INFO] Starting Streamlit server: {' '.join(server_cmd)}")
    server_proc = subprocess.Popen(
        server_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        if not wait_for_server(HEALTH_URL, timeout=30.0):
            print(
                "ERROR: Streamlit server did not become healthy within 30s",
                file=sys.stderr,
            )
            return 1

        print(f"[INFO] Server healthy at {HEALTH_URL}")

        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as exc:
                print(
                    f"ERROR: Chromium browser not available: {exc}\n"
                    "Install with: playwright install chromium",
                    file=sys.stderr,
                )
                return 2

            page = None
            try:
                page = browser.new_page(viewport={"width": 1600, "height": 1200})

                for index, (
                    label,
                    load_button,
                    expected_texts,
                    filename,
                    required_texts,
                ) in enumerate(FLOWS):
                    if index == 0:
                        page.goto(
                            BASE_URL,
                            wait_until="domcontentloaded",
                            timeout=UI_TIMEOUT_MS,
                        )
                    else:
                        reset_session(page)

                    page.wait_for_timeout(1_000)

                    capture_flow(
                        page,
                        label,
                        load_button,
                        expected_texts,
                        EVIDENCE_DIR / filename,
                        required_texts,
                    )
            except Exception as exc:
                print(f"ERROR: screenshot capture failed: {exc}", file=sys.stderr)
                return 1
            finally:
                if page is not None:
                    page.close()
                browser.close()

        print("[INFO] Screenshot capture complete; validating evidence.")
        if not validate_evidence():
            return 1

        print("[INFO] All screenshots captured successfully.")
        return 0

    finally:
        print("[INFO] Stopping Streamlit server ...")
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)
        print("[INFO] Server stopped.")


if __name__ == "__main__":
    sys.exit(main())
