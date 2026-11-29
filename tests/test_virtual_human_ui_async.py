import shutil
import subprocess
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from main import app


class VirtualHumanUiAsyncTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "Node.js is needed for the UI async regression harness")
    def test_actual_interview_javascript_handles_delayed_responses(self) -> None:
        html = TestClient(app).get("/").text
        script = Path(__file__).with_name("virtual_human_ui_async.cjs")
        result = subprocess.run(
            [shutil.which("node"), str(script)], input=html, text=True,
            capture_output=True, timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("UI async regressions passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
