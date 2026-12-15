"""Tests for RecoStream Hybrid Recommender."""

import unittest

from ml_engine import HybridRecommender


class TestRecoStream(unittest.TestCase):
    def test_feedback_shifts_recommendations_toward_liked_tags(self) -> None:
        rec = HybridRecommender()
        rec.record_feedback("c1", 1.0)  # nlp, deep-learning, python
        top_recs = rec.recommend(top_k=3)
        top_ids = [r["id"] for r in top_recs]
        self.assertIn("c9", top_ids)  # Vector Databases & Hybrid RAG (nlp)
        self.assertNotIn("c1", top_ids)


if __name__ == "__main__":
    unittest.main()
