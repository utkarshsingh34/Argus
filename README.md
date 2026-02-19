# Argus - Multi-Agent Research Pipeline

Named after Argus Panoptes, a many-eyed giant, Argus is an autonomous research pipeline that accepts a natural language query, decomposes it into sub-queries, searches the web via DuckDuckGo, extracts and ranks content using BM25 and semantic deduplication, and synthesizes a cited research report through a local LLM. It minimizes LLM calls by performing rule-based preprocessing and only invoking the model for query decomposition (when needed) and final report synthesis.

## Setup

### 1. Install Python dependencies

```bash
pip install duckduckgo-search ddgs trafilatura beautifulsoup4 pydantic pytest
pip install rank_bm25 sentence-transformers
pip install instructor openai anthropic spacy
pip install langgraph
pip install fastapi uvicorn
python -m spacy download en_core_web_sm
```

### 2. Install and configure Ollama

Install Ollama from [ollama.com](https://ollama.com), then pull the default model:

```bash
ollama pull qwen2.5:7b
```

Ensure Ollama is running (`ollama serve`) before using the pipeline.

### 3. Run the API server

```bash
uvicorn api.server:app --reload --port 8000
```

### 4. Run the React UI

Serve `ui/app.jsx` with any React setup (Vite, Create React App, etc.) on port 3000. The UI connects to the API at `http://localhost:8000/research`.

### 5. Run from CLI (no server needed)

```bash
python main.py "compare Python vs JavaScript for web development"
```

### 6. Run tests

```bash
pytest tests/ -v
```
## Some key design desicions

- **Rule-based decomposition before LLM.** Complexity scoring together with the spaCy coherence eliminates an LLM round-trip on a LOT of queries. This matters a lot given that decomposition is the critical step of the piepline before any search begins.

- **BM25 + semantic dedup before synthesis.** The LLM only sees 8 ranked, deduplicated sources because BM25 cuts noise (cheaply) and embeddings help remove duplicates. This keeps the synthesis prompt small and focused.

- **`run_in_executor` for sync parallelism.** Wraps blocking tool functions in a thread pool using `asyncio.gather` without rewriting them as async. In this way, we can keep tools simple and testable.

- **SSE server bypasses the LangGraph orchestrator.** This calls each pipeline stage directly in an async generator which yields an SSE event per stage. This allows us to have real-time streaming without forcing any callbacks into LangGraph's state machine.

## Architecture

- **`tools/search.py`** — DuckDuckGo search wrapper with exponential backoff retry; never raises to caller, returns empty list on failure.
- **`tools/extractor.py`** — Content extraction via trafilatura with BeautifulSoup fallback; truncates to 3000 chars.
- **`tools/ranker.py`** — Two-stage ranking: BM25 relevance scoring (keeps top 60%) followed by semantic deduplication using sentence-transformers all-MiniLM-L6-v2 (removes sources with >0.85 cosine similarity).
- **`llm/client.py`** — Backend-agnostic LLM client using instructor for structured Pydantic output; routes to Ollama (default) or Anthropic Claude.
- **`llm/schemas.py`** — All Pydantic output schemas (DecomposedQuery, ResearchReport) used for structured LLM responses.
- **`pipeline/decomposer.py`** — Query decomposition with complexity-score routing: rule-based splitting for medium-complexity queries with spaCy coherence checks, LLM fallback otherwise.
- **`pipeline/synthesizer.py`** — The only place a large LLM call happens; takes ranked sources and produces a structured ResearchReport.
- **`pipeline/orchestrator.py`** — LangGraph StateGraph wiring all stages together with conditional error routing at every node transition.
- **`api/server.py`** — FastAPI server with SSE streaming; runs each pipeline stage directly and yields progress events after each completes.
- **`ui/app.jsx`** — Single-file React component consuming SSE stream with live progress bar and full report rendering.
