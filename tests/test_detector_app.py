"""Unit tests for preprocessing, prediction logic, and Streamlit AppTest pages."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.predictor import load_model_bundle, predict_batch, predict_headline
from src.preprocess import clean_text, extract_source, preprocess_title

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "streamlit_app.py"


class TestPreprocessingAndPredictor(unittest.TestCase):
    def test_clean_text_removes_urls_and_punctuation(self) -> None:
        raw = "Check THIS out! https://example.com/news?id=1 @breaking"
        self.assertEqual(clean_text(raw), "check this out breaking")
        self.assertEqual(clean_text(None), "")

    def test_preprocess_preserves_negations(self) -> None:
        processed = preprocess_title("The senator did not and never will resign")
        tokens = processed.split()
        self.assertIn("not", tokens)
        self.assertIn("never", tokens)

    def test_extract_source(self) -> None:
        self.assertEqual(extract_source("gossipcop-2493749932"), "GossipCop")
        self.assertEqual(extract_source("politifact15014"), "PolitiFact")
        self.assertEqual(extract_source("unknown-123"), "Other")

    def test_predict_headline_and_batch(self) -> None:
        bundle = load_model_bundle()
        res = predict_headline(
            bundle,
            "Federal Reserve announces quarterly interest rate decision",
        )
        self.assertTrue(res["valid_input"])
        self.assertIn(res["label_name"], {"Fake", "Real"})
        self.assertAlmostEqual(res["prob_fake"] + res["prob_real"], 1.0, places=3)
        self.assertTrue(len(res["top_signals"]) > 0)

        fake_res = predict_headline(
            bundle,
            "Shocking rumor: Famous actor faked his own death to escape taxes",
            model_name="Logistic Regression",
        )
        self.assertEqual(fake_res["label_name"], "Fake")

        cnb_res = predict_headline(
            bundle,
            "NASA admits the Earth is actually flat and hides the edge in Antarctica",
            model_name="Complement Naive Bayes",
        )
        self.assertEqual(cnb_res["label_name"], "Fake")

        self.assertIn("XGBoost", bundle["models"])
        xgb_res = predict_headline(
            bundle,
            "Brad Pitt and Jennifer Aniston secretly reunite after shocking split",
            model_name="XGBoost",
        )
        self.assertTrue(xgb_res["valid_input"])
        self.assertEqual(xgb_res["label_name"], "Fake")
        self.assertAlmostEqual(xgb_res["prob_fake"] + xgb_res["prob_real"], 1.0, places=3)
        self.assertTrue(len(xgb_res["top_signals"]) > 0)
        self.assertTrue(
            all(s["direction"] in {"Fake", "Real"} for s in xgb_res["top_signals"])
        )

        empty_res = predict_headline(bundle, "https://example.com !!!")
        self.assertFalse(empty_res["valid_input"])
        self.assertEqual(empty_res["label_name"], "Insufficient text")

        batch_df = predict_batch(
            bundle,
            [
                "Scientists discover new exoplanet orbiting distant star",
                "Celebrity secretly married alien in underground bunker",
            ],
        )
        self.assertEqual(len(batch_df), 2)
        self.assertListEqual(
            list(batch_df.columns),
            ["Headline", "Prediction", "Confidence", "Fake probability", "Real probability"],
        )


class TestStreamlitAppPages(unittest.TestCase):
    def test_detector_page_loads_and_analyzes_headline(self) -> None:
        at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
        self.assertFalse(at.exception)

        # Load a held-out sample via button click
        at.button(key="load_sample_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.metric) >= 2)
        self.assertTrue(len(at.echarts_chart) >= 1)

        # Switch sensitivity mode and toggle cross-model comparison
        at.segmented_control(key="sensitivity_mode").set_value("Sensitive").run()
        self.assertFalse(at.exception)

        at.toggle(key="compare_all_models").set_value(True).run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.dataframe) >= 2)
        self.assertIn("XGBoost", at.dataframe[-1].value["Model"].tolist())
        self.assertEqual(len(at.dataframe[-1].value), 5)

        # Select XGBoost in sidebar and re-run
        at.selectbox(key="selected_model").select("XGBoost").run()
        self.assertFalse(at.exception)

        # Clear input
        at.button(key="clear_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.text_area(key="headline_input").value, "")

    def test_batch_analysis_page(self) -> None:
        at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
        at.selectbox(key="selected_model").select("XGBoost").run()
        at.switch_page("app_pages/batch_analysis.py").run()
        self.assertFalse(at.exception)

        at.text_area(key="batch_text_area").set_value(
            "Celebrities Join Tax March in Protest of Donald Trump\n"
            "Did Miley Cyrus and Liam Hemsworth secretly get married?"
        ).run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.metric) >= 4)
        self.assertEqual(len(at.dataframe[0].value), 2)

    def test_model_insights_page(self) -> None:
        at = AppTest.from_file(str(APP_PATH), default_timeout=15).run()
        at.selectbox(key="selected_model").select("XGBoost").run()
        at.switch_page("app_pages/model_insights.py").run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.dataframe) >= 3)
        self.assertIn("XGBoost", at.dataframe[0].value["Model"].tolist())
        self.assertTrue(len(at.echarts_chart) >= 4)


if __name__ == "__main__":
    unittest.main()
