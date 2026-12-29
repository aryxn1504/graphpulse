# GraphPulse — Knowledge Graph & GraphRAG Multi-Hop QA

A **Python + FastAPI** property knowledge graph and **k-hop BFS subgraph retrieval** engine comparing **Flat Top-1 Vector RAG** against **GraphRAG** across 1-hop, 2-hop, and 3-hop architecture queries.

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8010
pytest -v
```
