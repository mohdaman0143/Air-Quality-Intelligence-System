
from pathlib import Path
from playwright.sync_api import sync_playwright

# Project configuration

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "screenshots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DASHBOARD_URL = "http://localhost:8501"

# Dashboard pages and filenames

PAGES = {
    "Overview": "01_dashboard_overview.png",
    "Pollution Analysis": "02_pollution_analysis.png",
    "Station Map": "03_station_map.png",
    "PM2.5 Prediction": "04_pm25_prediction.png",
    "Model Performance": "05_model_performance.png",
    "About Project": "06_about_project.png"
}


def main():

    print("=" * 60)
    print("AUTOMATIC DASHBOARD SCREENSHOT GENERATOR")
    print("=" * 60)

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=True
        )

        page = browser.new_page(
            viewport={
                "width": 1920,
                "height": 1080
            },
            device_scale_factor=2
        )

        page.goto(
            DASHBOARD_URL,
            wait_until="domcontentloaded",
            timeout=60000
        )

        page.get_by_role(
            "radio",
            name="Overview",
            exact=True
        ).wait_for(timeout=60000)

        for page_name, filename in PAGES.items():

            print(f"\nCapturing: {page_name}")

            try:

                page.get_by_role(
                    "radio",
                    name=page_name,
                    exact=True
                ).check(force=True)

                # Wait for Streamlit and charts

                page.wait_for_timeout(5000)

                if page_name == "Station Map":
                    page.wait_for_timeout(5000)

                # Expand the scrollable dashboard

                page.add_style_tag(content="""
                    [data-testid="stMain"],
                    [data-testid="stAppViewContainer"],
                    [data-testid="stMainBlockContainer"] {
                        height: auto !important;
                        max-height: none !important;
                        overflow: visible !important;
                    }

                    [data-testid="stHeader"] {
                        position: relative !important;
                    }
                """)

                page.wait_for_timeout(1500)

                output_file = OUTPUT_DIR / filename

                page.screenshot(
                    path=str(output_file),
                    full_page=True,
                    animations="disabled",
                    timeout=60000
                )

                print(f"Saved: {output_file}")

            except Exception as error:

                print(f"Failed: {page_name}")
                print(error)

        browser.close()

    print("\n" + "=" * 60)
    print("SCREENSHOT CAPTURE FINISHED")
    print("=" * 60)

    print(f"\nOutput folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
