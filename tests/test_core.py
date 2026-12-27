"""Core tests. Run from the project root:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DATA_PATH  # noqa: E402
from src.data_loader import DatasetError, load_verses  # noqa: E402
from src.emotion import detect_categories  # noqa: E402
from src.prompts import find_citations  # noqa: E402
from src.rag_pipeline import GitaGuide  # noqa: E402
from src.safety import is_crisis  # noqa: E402


class DatasetTests(unittest.TestCase):
    def test_dataset_loads_with_unique_ids(self):
        df = load_verses(DATA_PATH)
        self.assertGreaterEqual(len(df), 15)
        self.assertIn("2.47", set(df["verse_id"]))
        self.assertEqual(df["verse_id"].duplicated().sum(), 0)

    def test_missing_dataset_raises_clear_error(self):
        with self.assertRaises(DatasetError):
            load_verses(ROOT / "does_not_exist.csv")


class EmotionTests(unittest.TestCase):
    def test_detects_fear_and_academic(self):
        cats = detect_categories("I am scared of failing my exams")
        self.assertIn("fear", cats)
        self.assertIn("academic", cats)

    def test_no_topic_for_neutral_text(self):
        self.assertEqual(detect_categories("hello there"), [])


class SafetyTests(unittest.TestCase):
    def test_crisis_detected(self):
        self.assertTrue(is_crisis("I want to die"))

    def test_normal_stress_not_flagged(self):
        self.assertFalse(is_crisis("I am stressed about exams"))


class CitationTests(unittest.TestCase):
    def test_finds_bracketed_and_inline_citations(self):
        found = find_citations("See [2.47] and Verse 9.22 for guidance.")
        self.assertEqual(found, {"2.47", "9.22"})


class GuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.guide = GitaGuide()

    def test_exam_fear_retrieves_2_47(self):
        resp = self.guide.ask("I am scared of failing my exams", use_llm=False)
        ids = [v["verse_id"] for v in resp.verses]
        self.assertIn("2.47", ids)
        self.assertEqual(resp.mode, "verses_only")

    def test_unknown_question_is_handled_honestly(self):
        resp = self.guide.ask("xyzzy plugh frobnicate", use_llm=False)
        self.assertTrue(resp.insufficient)
        self.assertEqual(resp.verses, [])

    def test_crisis_bypasses_retrieval(self):
        resp = self.guide.ask("I feel like I want to end my life", use_llm=False)
        self.assertTrue(resp.crisis)
        self.assertEqual(resp.verses, [])

    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            self.guide.ask("   ", use_llm=False)


if __name__ == "__main__":
    unittest.main()
