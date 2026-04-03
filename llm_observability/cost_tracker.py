"""
Track and report LLM API costs per call, session, and project.
Supports GPT-4o, Claude, and Gemini pricing models.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional

from loguru import logger

# Costs in USD per 1K tokens (as of 2025)
MODEL_COSTS: Dict[str, Dict[str, float]] = {
    "gpt-4o":              {"input": 0.005,    "output": 0.015},
    "gpt-4o-mini":         {"input": 0.00015,  "output": 0.0006},
    "gpt-4-turbo":         {"input": 0.010,    "output": 0.030},
    "claude-opus-4-6":     {"input": 0.015,    "output": 0.075},
    "claude-sonnet-4-6":   {"input": 0.003,    "output": 0.015},
    "claude-haiku-4-5":    {"input": 0.00025,  "output": 0.00125},
    "gemini-1.5-pro":      {"input": 0.00125,  "output": 0.005},
    "gemini-1.5-flash":    {"input": 0.000075, "output": 0.0003},
    "text-embedding-3-small": {"input": 0.00002, "output": 0.0},
    "text-embedding-3-large": {"input": 0.00013, "output": 0.0},
}


@dataclass
class LLMCall:
    """Records a single LLM API call with cost metadata."""
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    timestamp: datetime = field(default_factory=datetime.utcnow)
    session_id: str = ""
    purpose: str = "unknown"
    success: bool = True
    error: Optional[str] = None

    @property
    def cost_usd(self) -> float:
        """Calculate cost in USD based on model pricing."""
        costs = MODEL_COSTS.get(self.model, {"input": 0.01, "output": 0.03})
        return (
            self.input_tokens * costs["input"] +
            self.output_tokens * costs["output"]
        ) / 1000

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CostTracker:
    """
    Tracks LLM API costs across calls, sessions, and models.
    Provides daily and monthly reporting.
    """

    def __init__(self) -> None:
        self.calls: List[LLMCall] = []
        self._daily_budget: float = float("inf")

    def set_daily_budget(self, budget_usd: float) -> None:
        """Set a daily cost budget — alerts when exceeded."""
        self._daily_budget = budget_usd

    def record(self, call: LLMCall) -> None:
        """Record an LLM call and log its cost."""
        self.calls.append(call)
        logger.info(
            f"LLM call | model={call.model} | purpose={call.purpose} | "
            f"tokens={call.total_tokens} | cost=${call.cost_usd:.4f} | "
            f"latency={call.latency_ms:.0f}ms"
        )

        today_cost = self.cost_for_date(date.today())
        if today_cost > self._daily_budget:
            logger.warning(
                f"Daily budget exceeded! Spent ${today_cost:.2f} / ${self._daily_budget:.2f}"
            )

    def total_cost(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    def cost_for_date(self, target_date: date) -> float:
        return sum(
            c.cost_usd for c in self.calls
            if c.timestamp.date() == target_date
        )

    def cost_by_model(self) -> Dict[str, float]:
        totals: Dict[str, float] = defaultdict(float)
        for c in self.calls:
            totals[c.model] += c.cost_usd
        return dict(sorted(totals.items(), key=lambda x: x[1], reverse=True))

    def cost_by_session(self) -> Dict[str, float]:
        totals: Dict[str, float] = defaultdict(float)
        for c in self.calls:
            key = c.session_id or "no-session"
            totals[key] += c.cost_usd
        return dict(totals)

    def cost_by_purpose(self) -> Dict[str, float]:
        totals: Dict[str, float] = defaultdict(float)
        for c in self.calls:
            totals[c.purpose] += c.cost_usd
        return dict(totals)

    def tokens_by_model(self) -> Dict[str, int]:
        totals: Dict[str, int] = defaultdict(int)
        for c in self.calls:
            totals[c.model] += c.total_tokens
        return dict(totals)

    def daily_report(self) -> str:
        today = date.today()
        today_calls = [c for c in self.calls if c.timestamp.date() == today]
        today_cost = sum(c.cost_usd for c in today_calls)

        lines = [
            f"# LLM Cost Report — {today}",
            f"Total calls: {len(today_calls)}",
            f"Total cost: ${today_cost:.4f}",
            "",
            "## By Model",
        ]
        by_model: Dict[str, float] = defaultdict(float)
        for c in today_calls:
            by_model[c.model] += c.cost_usd
        for model, cost in sorted(by_model.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"  {model}: ${cost:.4f}")

        return "\n".join(lines)

    def export_json(self) -> str:
        return json.dumps(
            [
                {
                    "model": c.model,
                    "input_tokens": c.input_tokens,
                    "output_tokens": c.output_tokens,
                    "cost_usd": c.cost_usd,
                    "latency_ms": c.latency_ms,
                    "timestamp": c.timestamp.isoformat(),
                    "session_id": c.session_id,
                    "purpose": c.purpose,
                }
                for c in self.calls
            ],
            indent=2,
        )


# Singleton tracker for import convenience
tracker = CostTracker()
