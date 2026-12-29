"""Tests for GraphPulse k-hop subgraph traversal, multi-hop QA vs Flat RAG, and API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app, engine


def test_graph_rag_beats_flat_rag_on_multihop_queries():
    b = engine.run_benchmark()
    assert b["total_queries"] == 8
    assert b["graph_rag_accuracy_pct"] == 100.0
    assert b["flat_rag_accuracy_pct"] < b["graph_rag_accuracy_pct"]


def test_api_query_3hop():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        r = client.post("/api/query", json={"query_id": "q-prguard-aof"})
        assert r.status_code == 200
        d = r.json()
        assert d["flat_rag_hit"] is False
        assert d["graph_rag_hit"] is True
