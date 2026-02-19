import asyncio
import json
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from pipeline.decomposer import decompose_query
from pipeline.synthesizer import synthesize
from tools.extractor import ExtractedContent, extract
from tools.ranker import RankedSource, rank_sources
from tools.search import search

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Argus Research Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["POST"],
    allow_headers=["*"],
)


class ResearchRequest(BaseModel):
    query: str


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


async def _pipeline_generator(query: str):
    """Run each pipeline stage sequentially, yielding SSE events after each."""
    try:
        # --- Stage 1: Decompose ---
        loop = asyncio.get_event_loop()
        sub_queries = await loop.run_in_executor(None, decompose_query, query)
        yield _sse_event({"stage": "decomposed", "sub_queries": sub_queries})

        # --- Stage 2: Search (parallel fan-out) ---
        search_tasks = [loop.run_in_executor(None, search, sq) for sq in sub_queries]
        all_results = await asyncio.gather(*search_tasks)

        # Deduplicate by URL
        seen_urls: set[str] = set()
        deduped = []
        for results in all_results:
            for r in results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    deduped.append(r)

        yield _sse_event({"stage": "searching", "progress": 0.3})

        # --- Stage 3: Extract (parallel fan-out) ---
        extract_tasks = [loop.run_in_executor(None, extract, r.url) for r in deduped]
        extracted_raw = await asyncio.gather(*extract_tasks)
        extracted = [r for r in extracted_raw if r is not None]

        yield _sse_event({"stage": "extracting", "progress": 0.5})

        # --- Stage 4: Rank ---
        ranked = await loop.run_in_executor(None, rank_sources, extracted, query)

        yield _sse_event({"stage": "ranking", "source_count": len(ranked)})

        # --- Stage 5: Synthesize ---
        report = await loop.run_in_executor(None, synthesize, query, ranked)

        yield _sse_event({"stage": "complete", "report": report.model_dump()})

    except Exception as e:
        logger.error("Pipeline error: %s", e)
        yield _sse_event({"stage": "error", "message": str(e)})


@app.post("/research")
async def research(request: ResearchRequest):
    return StreamingResponse(
        _pipeline_generator(request.query),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
