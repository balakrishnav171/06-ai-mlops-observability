"""
Route LLM requests to the cheapest model based on query complexity.
Saves 40-60% vs always using GPT-4o.
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Optional

from loguru import logger


class QueryComplexity(str, Enum):
    SIMPLE  = "simple"   # → gpt-4o-mini / claude-haiku (~$0.0001/query)
    MEDIUM  = "medium"   # → claude-sonnet / gpt-4o (~$0.01/query)
    COMPLEX = "complex"  # → claude-opus / gpt-4o (~$0.05/query)


# Model options per complexity tier
ROUTING_TABLE: Dict[QueryComplexity, Dict[str, str]] = {
    QueryComplexity.SIMPLE: {
        "openai":     "gpt-4o-mini",
        "anthropic":  "claude-haiku-4-5",
        "google":     "gemini-1.5-flash",
    },
    QueryComplexity.MEDIUM: {
        "openai":     "gpt-4o",
        "anthropic":  "claude-sonnet-4-6",
        "google":     "gemini-1.5-pro",
    },
    QueryComplexity.COMPLEX: {
        "openai":     "gpt-4o",
        "anthropic":  "claude-opus-4-6",
        "google":     "gemini-1.5-pro",
    },
}

# Keywords that suggest complex reasoning needed
COMPLEX_KEYWORDS = [
    "analyze", "compare", "synthesize", "architect", "design",
    "explain in detail", "step by step", "comprehensive", "thorough",
    "root cause", "performance tuning", "security audit", "refactor",
]

# Simple patterns — quick factual lookups
SIMPLE_PATTERNS = [
    r"what is\b", r"define\b", r"when did\b", r"who is\b",
    r"list\b", r"how many\b", r"what does .* mean",
]


class ModelRouter:
    """
    Routes LLM requests to cost-appropriate models.

    Complexity classification:
    - SIMPLE:  short queries, factual lookups, embeddings
    - MEDIUM:  troubleshooting, explanations, code review
    - COMPLEX: architecture design, multi-step reasoning, security audits
    """

    def __init__(self, preferred_provider: str = "anthropic") -> None:
        self.preferred_provider = preferred_provider
        self._routing_log: List[Dict] = []

    def classify_complexity(self, query: str) -> QueryComplexity:
        """Classify query complexity using heuristics."""
        query_lower = query.lower().strip()
        word_count = len(query_lower.split())

        # Short queries → simple
        if word_count <= 10:
            for pattern in SIMPLE_PATTERNS:
                if re.search(pattern, query_lower):
                    return QueryComplexity.SIMPLE
            if word_count <= 5:
                return QueryComplexity.SIMPLE

        # Complex keywords → complex
        if any(kw in query_lower for kw in COMPLEX_KEYWORDS):
            return QueryComplexity.COMPLEX

        # Long detailed queries → complex
        if word_count > 100:
            return QueryComplexity.COMPLEX

        # Multi-step or multi-question → medium/complex
        if "?" in query and query.count("?") > 2:
            return QueryComplexity.COMPLEX

        # Default to medium for most queries
        return QueryComplexity.MEDIUM

    def route(self, query: str, provider: Optional[str] = None) -> str:
        """Return the optimal model name for this query."""
        provider = provider or self.preferred_provider
        complexity = self.classify_complexity(query)
        model = ROUTING_TABLE[complexity].get(provider, ROUTING_TABLE[complexity]["openai"])

        self._routing_log.append({
            "query_preview": query[:80],
            "complexity": complexity,
            "model": model,
            "provider": provider,
        })

        logger.info(f"Routing to {model} (complexity={complexity}, words={len(query.split())})")
        return model

    def estimate_savings(
        self, queries: List[str], baseline_model: str = "gpt-4o"
    ) -> Dict[str, float]:
        """Estimate monthly cost savings vs always using the baseline model."""
        from repos.shared.config import MODEL_COSTS  # type: ignore

        baseline_cost_per_query = 0.010  # ~$0.01 per gpt-4o query (avg)
        routed_total = 0.0
        baseline_total = len(queries) * baseline_cost_per_query

        APPROX_COSTS = {
            "gpt-4o":            0.010,
            "gpt-4o-mini":       0.0001,
            "claude-opus-4-6":   0.050,
            "claude-sonnet-4-6": 0.008,
            "claude-haiku-4-5":  0.0002,
            "gemini-1.5-flash":  0.0001,
            "gemini-1.5-pro":    0.005,
        }

        for query in queries:
            model = self.route(query)
            routed_total += APPROX_COSTS.get(model, 0.01)

        saving = baseline_total - routed_total
        saving_pct = (saving / baseline_total * 100) if baseline_total > 0 else 0

        return {
            "baseline_total_usd": baseline_total,
            "routed_total_usd": routed_total,
            "saving_usd": saving,
            "saving_percent": saving_pct,
            "queries_analyzed": len(queries),
        }


# Singleton
router = ModelRouter()
