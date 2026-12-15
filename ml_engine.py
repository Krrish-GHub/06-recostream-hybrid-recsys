"""RecoStream Hybrid Matrix Factorization & UCB Bandit Recommender.

Combines:
1. Content-based tag cosine similarity (handles cold-start users).
2. Online SGD latent-factor collaborative filtering updates as users rate items.
3. Upper Confidence Bound (UCB1) exploration bonus to avoid filter bubbles.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List


ITEMS: List[Dict[str, object]] = [
    {"id": "c1", "title": "Transformers & Attention From Scratch", "tags": ["nlp", "deep-learning", "python"]},
    {"id": "c2", "title": "Streaming Anomaly Detection for IoT", "tags": ["timeseries", "iot", "python"]},
    {"id": "c3", "title": "Graph Neural Networks for Fraud", "tags": ["graphs", "fintech", "deep-learning"]},
    {"id": "c4", "title": "Reinforcement Learning for Energy Grids", "tags": ["rl", "climate", "optimization"]},
    {"id": "c5", "title": "Computer Vision Medical Triage", "tags": ["vision", "healthcare", "deep-learning"]},
    {"id": "c6", "title": "MLOps & Feature Stores at Scale", "tags": ["mlops", "systems", "python"]},
    {"id": "c7", "title": "Bayesian Active Learning", "tags": ["bayesian", "healthcare", "probabilistic"]},
    {"id": "c8", "title": "Causal Inference for Product Growth", "tags": ["causal", "fintech", "probabilistic"]},
    {"id": "c9", "title": "Vector Databases & Hybrid RAG", "tags": ["nlp", "systems", "rag"]},
    {"id": "c10", "title": "Precision Agriculture with Gradient Boosting", "tags": ["climate", "tabular", "python"]},
]


class HybridRecommender:
    """Online latent-factor + tag-similarity + UCB1 recommender."""

    def __init__(self, k_factors: int = 4) -> None:
        rng = random.Random(77)
        self.k = k_factors
        self.item_factors: Dict[str, List[float]] = {
            item["id"]: [rng.uniform(-0.2, 0.2) for _ in range(k_factors)]  # type: ignore[index]
            for item in ITEMS
        }
        self.user_factor: List[float] = [0.0] * k_factors
        self.ratings: Dict[str, float] = {}
        self.impressions: Dict[str, int] = {item["id"]: 1 for item in ITEMS}  # type: ignore[index]
        self.total_steps = len(ITEMS)

    def record_feedback(self, item_id: str, rating: float, lr: float = 0.25) -> None:
        """Update user latent vector via online SGD on explicit rating [0..1]."""
        if item_id not in self.item_factors:
            return
        self.ratings[item_id] = rating
        self.impressions[item_id] += 1
        self.total_steps += 1

        q = self.item_factors[item_id]
        pred = sum(u * qi for u, qi in zip(self.user_factor, q))
        err = rating - pred
        for i in range(self.k):
            self.user_factor[i] += lr * (err * q[i] - 0.02 * self.user_factor[i])
            q[i] += lr * (err * self.user_factor[i] - 0.02 * q[i])

    def _tag_similarity(self, item: Dict[str, object]) -> float:
        liked_tags = set()
        for iid, r in self.ratings.items():
            if r >= 0.7:
                match = next((it for it in ITEMS if it["id"] == iid), None)
                if match:
                    liked_tags.update(match["tags"])  # type: ignore[arg-type]
        if not liked_tags:
            return 0.25
        item_tags = set(item["tags"])  # type: ignore[arg-type]
        overlap = len(liked_tags & item_tags)
        return overlap / math.sqrt(len(liked_tags) * len(item_tags))

    def recommend(self, top_k: int = 5, explore_weight: float = 0.22) -> List[Dict[str, object]]:
        scored = []
        for item in ITEMS:
            iid = str(item["id"])
            if iid in self.ratings:
                continue
            q = self.item_factors[iid]
            cf_score = 1.0 / (1.0 + math.exp(-sum(u * qi for u, qi in zip(self.user_factor, q))))
            content_score = self._tag_similarity(item)
            ucb_bonus = explore_weight * math.sqrt(math.log(self.total_steps + 1) / self.impressions[iid])
            total = 0.5 * cf_score + 0.5 * content_score + ucb_bonus
            scored.append(
                {
                    "id": iid,
                    "title": item["title"],
                    "tags": item["tags"],
                    "score": round(total, 4),
                    "cf_score": round(cf_score, 3),
                    "content_score": round(content_score, 3),
                    "ucb_bonus": round(ucb_bonus, 3),
                }
            )
        scored.sort(key=lambda x: float(x["score"]), reverse=True)
        return scored[:top_k]
