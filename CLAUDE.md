# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

TradingAgents-CN is a Chinese-enhanced multi-agent stock analysis platform built on [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents). It uses LLM-powered agents to perform comprehensive stock research for A-share, HK, and US markets. The system is for learning and research only — not live trading.

**License**: Hybrid — `app/` (FastAPI backend) and `frontend/` (Vue 3 frontend) are proprietary and require commercial authorization. All other code is Apache 2.0.

## Tech Stack

- **Python 3.10+**, managed via `uv` or `pip`
- **Core**: LangGraph + LangChain for multi-agent orchestration
- **Backend** (`app/`): FastAPI + Uvicorn, MongoDB + Redis, SSE/WebSocket
- **Frontend** (`frontend/`): Vue 3 + Vite + Element Plus + TypeScript + Pinia
- **Data sources**: AkShare, Tushare, BaoStock, YFinance, Finnhub
- **Deployment**: Docker Compose (backend, frontend, MongoDB, Redis)

## Build & Run Commands

### Install (local development)
```bash
pip install -e .          # or: uv pip install -e .
```

### Run CLI analysis
```bash
python main.py                           # default config (NVDA)
python -m cli.main                       # interactive CLI
```

### Run backend
```bash
cd app && python main.py                 # FastAPI on :8000
```

### Run frontend
```bash
cd frontend
yarn install
yarn dev                                 # Vite dev server
yarn build                               # production build
```

### Docker (full stack)
```bash
docker-compose up -d                     # starts backend(:8000), frontend(:3000), MongoDB, Redis
```

### Tests
```bash
pytest                                   # runs unit tests (integration tests are skipped by default)
pytest -m integration                    # run integration tests
pytest tests/path/to/test_file.py        # run a single test file
```

## Architecture

### Multi-Agent Graph (`tradingagents/graph/`)

The core workflow is a LangGraph state machine orchestrated by `TradingAgentsGraph` ([trading_graph.py](tradingagents/graph/trading_graph.py)). The pipeline:

1. **Analysts** (parallel) — each generates a report:
   - Market Analyst, Social Media Analyst, News Analyst, Fundamentals Analyst
   - A-share China Market Analyst (`china_market_analyst.py`) for domestic stocks
2. **Researchers** — Bull vs Bear debate mediated by a Research Manager
3. **Risk Debate** — Aggressive, Conservative, and Neutral debators, moderated by a Risk Manager
4. **Trader** — produces final trading decision

Key graph files:
- `setup.py` — builds the LangGraph `StateGraph`, wires nodes and edges
- `propagation.py` — creates initial `AgentState`, handles streaming config
- `signal_processing.py` — post-processing of agent outputs
- `conditional_logic.py` — graph edge conditions (debate rounds, etc.)
- `reflection.py` — memory and reflection after analysis

State flows through `AgentState`, `InvestDebateState`, and `RiskDebateState` typed dicts.

### LLM Client Layer (`tradingagents/llm_clients/`)

`create_llm_client()` factory dispatches to provider-specific clients. All providers use OpenAI-compatible API except Google (langchain-google-genai) and Anthropic (langchain-anthropic). Provider aliases: dashscope→qwen, zhipu→glm, siliconflow→openai.

`create_llm_by_provider()` in `trading_graph.py` is the higher-level entry point that resolves API keys from env vars or DB config before delegating to the factory.

Supports mixed-mode: quick_think_llm and deep_think_llm can come from different providers (`quick_provider` / `deep_provider` config keys).

### Data Layer (`tradingagents/dataflows/`)

- `interface.py` — unified API for all data fetching (news, financials, technicals, market data)
- `data_source_manager.py` — manages data source switching and fallback chains
- `optimized_china_data.py` — A-share specific data handling
- `providers/` — market-specific providers: `us/`, `china/`, `hk/`
- `cache/` — file-based and Redis caching

### Configuration (`tradingagents/config/`)

- `config_manager.py` — runtime config management (DB-backed settings)
- `providers_config.py` — LLM provider registry
- `database_manager.py` — MongoDB connection management
- `env_utils.py` — `.env` file loading
- `default_config.py` (at package root) — default values for LLM provider, models, debate rounds, etc.

### Backend (`app/`)

FastAPI application with JWT auth, MongoDB/Redis storage, and background workers for data sync. Routers in `app/routers/` cover: auth, analysis, screening, SSE, stocks, sync, reports, cache, config, and more. Workers in `app/worker/` handle Tushare/AkShare/BaoStock data synchronization.

### Frontend (`frontend/`)

Vue 3 SPA. Key dependencies: Element Plus UI, ECharts, vue-router, Pinia stores. Build with Vite.

## Key Configuration

Environment is configured via `.env` (see `.env.example`). Critical env vars:
- `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `AIHUBMIX_API_KEY`, etc. — LLM provider keys
- `TRADINGAGENTS_MONGODB_URL`, `TRADINGAGENTS_REDIS_URL` — database connections
- `ONLINE_TOOLS_ENABLED`, `ONLINE_NEWS_ENABLED`, `REALTIME_DATA_ENABLED` — feature flags

Default config (`tradingagents/default_config.py`): OpenAI provider, `o4-mini` deep model, `gpt-4o-mini` quick model, 1 debate round each.
