"""Exercise the actual local form with a synthetic test response only."""
import csv
import io
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path


class ListenerFormTest(unittest.TestCase):
    def test_local_form(self):
        if not importlib.util.find_spec("playwright"):
            self.skipTest("Playwright unavailable")
        from playwright.sync_api import sync_playwright
        edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
        if not edge.exists():
            self.skipTest("Edge unavailable")
        form = Path(__file__).resolve().parents[2] / ".work/listener_study_final/listen.html"
        if not form.exists():
            self.skipTest("Generate the local form first")
        if not os.environ.get("DS300_BROWSER_CHILD"):
            subprocess.run([sys.executable, "-X", "utf8", "-B", "-m", "unittest", "assistant.tests.test_listener_form"],
                           env={**os.environ, "DS300_BROWSER_CHILD": "1"}, check=True, timeout=45)
            return
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=str(edge), headless=True)
            page = browser.new_page(accept_downloads=True)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(form.as_uri())
            self.assertGreater(page.locator("#query option").count(), 0)
            self.assertEqual(page.locator("#seeds a").count(), 3)
            page.locator("#listener").fill("synthetic_test")
            for item in page.locator("#items select").all():
                item.select_option("2")
            with page.expect_download() as event:
                page.locator("#save").click()
            content = Path(event.value.path()).read_text(encoding="utf-8-sig")
            rows = list(csv.DictReader(io.StringIO(content)))
            self.assertTrue(rows and all(r["listener"] == "synthetic_test" and r["rating"] == "2" for r in rows))
            self.assertEqual(errors, [])
            browser.close()
