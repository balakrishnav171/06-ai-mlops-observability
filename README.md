# 📈 AI/MLOps Observability Platform

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org/)
[![Prometheus](https://img.shields.io/badge/Prometheus-metrics-E6522C.svg)](https://prometheus.io/)
[![Grafana](https://img.shields.io/badge/Grafana-dashboards-F46800.svg)](https://grafana.com/)
[![LangSmith](https://img.shields.io/badge/LangSmith-tracing-green.svg)](https://smith.langchain.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Complete observability stack for LLM-powered agents** — track costs, latency, errors, and model drift. Includes Prometheus metrics, Grafana dashboards, LangSmith tracing, data drift detection, and a model router that cuts LLM costs by 40-60%.

---

## 📐 Architecture

```
LangChain / LangGraph Agents
         │
         ├──► LangSmith Tracing (full chain visibility)
         │
         ├──► Prometheus Metrics
         │    ├── llm_request_duration_seconds (histogram)
         │    ├── llm_tokens_total (counter)
         │    ├── llm_request_errors_total (counter)
         │    └── agent_task_* (gauges, counters)
         │              │
         │              ▼
         │         Grafana Dashboards
         │         ├── LLM Overview (cost + latency)
         │         ├── Agent Performance
         │         └─�� RAG Quality
         │
         ├──► Cost Tracker (per call, session, model)
         │
         └──► Drift Detector (data + model output drift)

Model Router ──► routes to cheapest capable model
                 SIMPLE → haiku/gpt-4o-mini
                 MEDIUM → sonnet/gpt-4o
                 COMPLEX → opus/gpt-4o
```

---

## ✨ Features

| Feature | Description | Impact |
|---------|-------------|--------|
| **LLM Cost Tracking** | Per-call, session, model cost in USD | Know exactly what you're spending |
| **P50/P95/P99 Latency** | Rolling percentile tracking per model | Catch degradation early |
| **Model Router** | Routes to cheapest model by complexity | **40-60% cost savings** |
| **LangSmith Tracing** | Full chain + agent run visibility | Debug failures in production |
| **Data Drift Detection** | KS test on input distributions | Catch distribution shift |
| **SageMaker Monitor** | AWS ML endpoint monitoring | Model performance in prod |
| **8+ Alert Rules** | Prometheus alerting for LLM issues | Proactive incident response |
| **3 Grafana Dashboards** | LLM, agent, RAG quality dashboards | Single-pane observability |

---

## 📊 Metrics Catalog

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `llm_request_duration_seconds` | Histogram | model, purpose | Request latency |
| `llm_request_errors_total` | Counter | model, error_type | Error count |
| `llm_tokens_total` | Counter | model, token_type | Token usage |
| `llm_active_requests` | Gauge | model | In-flight requests |
| `agent_task_total` | Counter | agent_id, status | Task completions |
| `agent_task_queue_depth` | Gauge | - | Pending tasks |

---

## 💰 Cost Optimization

The `ModelRouter` classifies query complexity and routes to the cheapest capable model:

```
SIMPLE  queries → claude-haiku ($0.0002/query)   vs GPT-4o ($0.010)  → 98% savings
MEDIUM  queries → claude-sonnet ($0.008/query)   vs GPT-4o ($0.010)  → 20% savings
COMPLEX queries → claude-opus ($0.050/query)     vs GPT-4o ($0.010)  → higher quality

Average: 40-60% cost reduction on typical SRE workloads
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/balakrishna-valluri-bala/ai-mlops-observability.git
cd ai-mlops-observability

pip install -r requirements.txt

# Set env vars
export LANGCHAIN_API_KEY=your_langsmith_key
export OPENAI_API_KEY=your_openai_key
export ANTHROPIC_API_KEY=your_anthropic_key

# Start Prometheus metrics server
python prometheus/llm_metrics.py

# Use the model router
python -c "
from cost_optimization.model_router import router
model = router.route('How do I fix CrashLoopBackOff?')
print(f'Routed to: {model}')
"

# Track costs
python -c "
from llm_observability.cost_tracker import tracker, LLMCall
from datetime import datetime
tracker.record(LLMCall(model='claude-sonnet-4-6', input_tokens=500, output_tokens=200, latency_ms=1500, purpose='sre-diagnosis'))
print(tracker.daily_report())
"
```

---

## 📜 License

MIT — [Balakrishna V](https://github.com/balakrishna-valluri-bala)
