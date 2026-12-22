
from pathlib import Path
import re
from playwright.sync_api import sync_playwright

# Project configuration
BASE_DIR = Path(__file__).resolve().parents[1]
SCREENSHOT_DIR = BASE_DIR / "screenshots" / "v2"

DASHBOARD_URL = "http://localhost:8501"

SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)


def capture_screenshots():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2")
    print("AUTOMATED DASHBOARD SCREENSHOTS")
    print("=" * 65)

    successful = 0
    failed = 0

    with sync_playwright() as playwright:

        browser = playwright.chromium.launch(
            headless=False
        )

        page = browser.new_page(
            viewport={
                "width": 1920,
                "height": 1080
            },
            device_scale_factor=1
        )

        try:
            print("\nOpening Streamlit Dashboard...")

            page.goto(
                DASHBOARD_URL,
                timeout=120000
            )

            sidebar = page.get_by_test_id("stSidebar")

            sidebar.wait_for(timeout=120000)

            page.wait_for_timeout(8000)

            navigation = sidebar.get_by_role("radio")

            total_pages = navigation.count()

            if total_pages == 0:
                raise RuntimeError(
                    "Sidebar radio navigation not found."
                )

            page_names = [
                navigation.nth(i).evaluate(
                    "(el) => el.closest('label').innerText"
                ).strip()
                for i in range(total_pages)
            ]

            print(f"\nDetected pages: {total_pages}")

            for name in page_names:
                print(f" - {name}")

            for index, name in enumerate(page_names, start=1):

                try:
                    print(f"\nCapturing: {name}")

                    sidebar.get_by_role("radio").nth(
                        index - 1
                    ).check(force=True)

                    page.wait_for_timeout(7000)

                    errors = page.get_by_test_id("stException")

                    if errors.count() > 0:
                        raise RuntimeError(
                            "Streamlit application error detected."
                        )

                    safe_name = re.sub(
                        r"[^a-zA-Z0-9]+",
                        "_",
                        name.lower()
                    ).strip("_")

                    filename = (
                        f"{index:02d}_{safe_name}.png"
                    )

                    screenshot_path = (
                        SCREENSHOT_DIR / filename
                    )

                    page.screenshot(
                        path=str(screenshot_path),
                        full_page=True,
                        animations="disabled"
                    )

                    successful += 1

                    print(f"SUCCESS: {filename}")

                except Exception as error:

                    failed += 1

                    print(f"FAILED: {name}")
                    print(f"Reason: {error}")

        finally:
            browser.close()

    print("\n" + "=" * 65)
    print("SCREENSHOT EXECUTION SUMMARY")
    print("=" * 65)

    print(f"Successful Screenshots: {successful}")
    print(f"Failed Screenshots: {failed}")
    print(f"Output Folder: {SCREENSHOT_DIR}")

    if failed == 0 and successful > 0:
        print("SCREENSHOTS CAPTURED SUCCESSFULLY")
    else:
        print("SCREENSHOTS REQUIRE REVIEW")


if __name__ == "__main__":
    capture_screenshots()
