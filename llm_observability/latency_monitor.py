"""
Monitor LLM call latency with P50/P95/P99 percentiles.
Exports metrics to Prometheus.
"""
from __future__ import annotations

import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, Generator, List, Optional

from loguru import logger
from prometheus_client import Counter, Gauge, Histogram

# Prometheus metrics
LLM_LATENCY = Histogram(
    "llm_request_duration_seconds",
    "LLM request latency in seconds",
    ["model", "purpose"],
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0],
)

LLM_ERRORS = Counter(
    "llm_request_errors_total",
    "Total LLM request errors",
    ["model", "error_type"],
)

LLM_TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Total tokens consumed",
    ["model", "token_type"],  # token_type: input | output
)

LLM_ACTIVE_REQUESTS = Gauge(
    "llm_active_requests",
    "Currently in-flight LLM requests",
    ["model"],
)


class LatencyMonitor:
    """
    Tracks LLM call latencies and exports Prometheus metrics.
    Calculates rolling P50/P95/P99 per model.
    """

    def __init__(self, window_size: int = 1000) -> None:
        self._samples: Dict[str, List[float]] = defaultdict(list)
        self._window_size = window_size

    @contextmanager
    def track(
        self,
        model: str,
        purpose: str = "unknown",
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> Generator[None, None, None]:
        """Context manager to time an LLM call and record metrics."""
        start = time.perf_counter()
        LLM_ACTIVE_REQUESTS.labels(model=model).inc()
        try:
            yield
            elapsed = time.perf_counter() - start
            LLM_LATENCY.labels(model=model, purpose=purpose).observe(elapsed)
            if input_tokens:
                LLM_TOKENS_TOTAL.labels(model=model, token_type="input").inc(input_tokens)
            if output_tokens:
                LLM_TOKENS_TOTAL.labels(model=model, token_type="output").inc(output_tokens)

            # Store sample (rolling window)
            samples = self._samples[model]
            samples.append(elapsed)
            if len(samples) > self._window_size:
                self._samples[model] = samples[-self._window_size:]

            logger.debug(f"LLM {model} latency: {elapsed:.2f}s purpose={purpose}")

        except Exception as e:
            LLM_ERRORS.labels(model=model, error_type=type(e).__name__).inc()
            raise
        finally:
            LLM_ACTIVE_REQUESTS.labels(model=model).dec()

    def percentiles(self, model: str) -> Dict[str, float]:
        """Get P50/P95/P99 latency for a model (rolling window)."""
        samples = sorted(self._samples.get(model, []))
        if not samples:
            return {}
        n = len(samples)
        return {
            "p50":  samples[int(n * 0.50)],
            "p95":  samples[int(n * 0.95)],
            "p99":  samples[int(n * 0.99)],
            "min":  samples[0],
            "max":  samples[-1],
            "mean": statistics.mean(samples),
            "count": n,
        }

    def all_percentiles(self) -> Dict[str, Dict[str, float]]:
        """Get percentiles for all tracked models."""
        return {model: self.percentiles(model) for model in self._samples}

    def is_degraded(self, model: str, p99_threshold_seconds: float = 10.0) -> bool:
        """Return True if model P99 latency exceeds threshold."""
        p = self.percentiles(model)
        if not p:
            return False
        return p.get("p99", 0) > p99_threshold_seconds


# Singleton
monitor = LatencyMonitor()
