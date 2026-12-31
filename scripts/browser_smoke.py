"""Run with both local services and Chrome available."""

import os

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 980})
    page.set_default_timeout(50000)
    page.goto(os.getenv("DASHBOARD_URL", "http://127.0.0.1:8501"))
    page.get_by_text("API ready", exact=True).first.wait_for()

    def check():
        page.wait_for_timeout(900)
        assert not page.locator('[data-testid="stException"]').count()

    for i, title in enumerate(
        [
            "Cross-Brand Clothing",
            "Personalized Fit",
            "Cross-Brand Size Recommendation",
            "Product Fit Risk",
            "Model Benchmark",
            "Explainable AI",
            "Dataset Quality",
            "Submit Fit Feedback",
        ]
    ):
        page.locator('[data-testid="stRadio"] label').filter(
            has_text=[
                "Overview",
                "Personalized Fit Prediction",
                "Cross-Brand Size Comparison",
                "Product & Review Intelligence",
                "Model Comparison",
                "Explainable AI",
                "Dataset & Methodology",
                "Feedback",
            ][i]
        ).last.click()
        page.get_by_role("heading", name=title).first.wait_for()
        check()
        print(title)
        if i == 0:
            page.get_by_text("82,413", exact=True).first.wait_for()
            page.locator(".js-plotly-plot").nth(1).wait_for()
            page.screenshot(path="reports/figures/dashboard.png")
        if i in (1, 2, 3, 7):
            button, expected = {
                1: ("Predict Fit", "Predicted Fit Outcome"),
                2: ("Compare Sizes Across Brands", "Chart source"),
                3: ("Search Reviews", "Method used"),
                7: ("Save Feedback", "feedback not persisted"),
            }[i]
            if i == 3:
                page.get_by_label("Filter reviews by item ID").fill("699784")
            if i == 7:
                page.get_by_role("button", name=button).wait_for()
                if page.get_by_text("MongoDB connected", exact=False).count():
                    print("Skipped write to connected database")
                    continue
            page.get_by_role("button", name=button).click()
            if i == 2:
                expected = "International equivalents"
            page.get_by_text(expected, exact=False).first.wait_for()
            check()
            if i == 1:
                page.get_by_text("Model used: category", exact=False).first.wait_for()
            if i == 3:
                page.get_by_text("Similarity:", exact=False).first.wait_for()
            print(button)
    browser.close()
