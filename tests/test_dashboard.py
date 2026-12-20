import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_all_recorded_evaluations_render_without_errors(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=20).run()
        self.assertEqual(len(app.exception), 0)
        for choice in ['New SPY holdout · 2026', 'Original SPY baselines · 2024–2025']:
            app.sidebar.selectbox[0].select(choice).run()
            self.assertEqual(len(app.exception), 0)
        if len(app.select_slider):
            app.select_slider[0].set_value('All').run()
            self.assertEqual(len(app.exception), 0)
