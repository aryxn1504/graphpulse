"""FastAPI server for GraphPulse Knowledge Graph & GraphRAG Multi-Hop QA."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .config import FRONTEND_PATH
from .corpus import MULTI_HOP_QUERIES
from .graph import GraphRAGEngine

app = FastAPI(
    title="GraphPulse — Knowledge Graph + GraphRAG Multi-Hop QA",
    description="Entity/relation property graph with k-hop BFS subgraph traversal and multi-hop QA evaluation vs. Flat Vector RAG.",
    version="1.0.0",
)

engine = GraphRAGEngine()


class QueryRequest(BaseModel):
    query_id: str | None = None
    question: str | None = None


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    if FRONTEND_PATH.exists():
        return FileResponse(FRONTEND_PATH)
    return HTMLResponse("<h1>GraphPulse API running. Visit /docs</h1>")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "nodes": len(engine.kg.nodes), "edges": len(engine.kg.edges)}


@app.get("/api/graph")
def get_graph() -> dict[str, Any]:
    return {
        "nodes": sorted(engine.kg.nodes),
        "edges": [{"src": s, "rel": r, "dst": d} for s, r, d in engine.kg.edges],
        "queries": [
            {"query_id": q.query_id, "question": q.question, "expected": q.expected_answer, "hops": q.required_hops}
            for q in MULTI_HOP_QUERIES
        ],
    }


@app.post("/api/query")
def query_graph(req: QueryRequest) -> dict[str, Any]:
    if req.query_id:
        for q in MULTI_HOP_QUERIES:
            if q.query_id == req.query_id:
                res = engine.answer_query(q.question, expected_answer=q.expected_answer)
                res["expected_answer"] = q.expected_answer
                res["hops"] = q.required_hops
                return res
    return engine.answer_query(req.question or MULTI_HOP_QUERIES[0].question)


@app.post("/api/benchmark")
def benchmark() -> dict[str, Any]:
    return engine.run_benchmark()
