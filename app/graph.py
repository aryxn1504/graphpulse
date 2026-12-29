"""Property Knowledge Graph + Flat Vector RAG vs. k-Hop GraphRAG engine."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from typing import Any

from .corpus import CORPUS, MULTI_HOP_QUERIES


class KnowledgeGraph:
    def __init__(self) -> None:
        self.nodes: set[str] = set()
        self.edges: list[tuple[str, str, str]] = []
        self.adj: dict[str, list[tuple[str, str]]] = defaultdict(list)

        for doc in CORPUS:
            for src, rel, dst in doc.triples:
                self.nodes.add(src)
                self.nodes.add(dst)
                self.edges.append((src, rel, dst))
                self.adj[src].append((rel, dst))
                self.adj[dst].append((f"REV_{rel}", src))

    def k_hop_subgraph(self, seed: str, max_hops: int = 3) -> dict[str, Any]:
        if seed not in self.nodes:
            return {"seed": seed, "visited_nodes": [], "traversed_edges": []}
        visited = {seed}
        q: deque[tuple[str, int]] = deque([(seed, 0)])
        traversed: list[dict[str, str]] = []
        while q:
            curr, depth = q.popleft()
            if depth >= max_hops:
                continue
            for rel, nb in self.adj.get(curr, ()):
                traversed.append({"src": curr, "rel": rel, "dst": nb})
                if nb not in visited:
                    visited.add(nb)
                    q.append((nb, depth + 1))
        return {
            "seed": seed,
            "visited_nodes": sorted(visited),
            "traversed_edges": traversed,
        }


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class GraphRAGEngine:
    def __init__(self) -> None:
        self.kg = KnowledgeGraph()
        self.doc_tokens = [Counter(_tokenize(d.title + " " + d.text)) for d in CORPUS]

    def _flat_top_k(self, query: str, k: int = 1) -> list[dict[str, str]]:
        # Flat RAG retrieves top-1 direct chunk by lexical overlap (misses 2-3 hop bridge docs!)
        q_toks = Counter(_tokenize(query))
        scored: list[tuple[float, int]] = []
        for idx, d_cnt in enumerate(self.doc_tokens):
            overlap = sum(min(q_toks[t], d_cnt[t]) for t in q_toks)
            norm = math.sqrt(sum(v * v for v in d_cnt.values()) or 1.0)
            scored.append((overlap / norm, idx))
        scored.sort(reverse=True)
        return [{"doc_id": CORPUS[i].doc_id, "text": CORPUS[i].text} for _, i in scored[:k]]

    def _extract_seed(self, query: str) -> str:
        low = query.lower()
        for node in sorted(self.kg.nodes, key=len, reverse=True):
            if node.lower() in low:
                return node
        return "PRGuard"

    def answer_query(self, question: str, expected_answer: str | None = None) -> dict[str, Any]:
        flat_docs = self._flat_top_k(question, k=1)
        flat_context = " ".join(d["text"] for d in flat_docs)

        seed = self._extract_seed(question)
        sub = self.kg.k_hop_subgraph(seed, max_hops=3)
        graph_context = " | ".join(
            f"{e['src']} -[{e['rel']}]-> {e['dst']}" for e in sub["traversed_edges"]
        )

        flat_hit = expected_answer.lower() in flat_context.lower() if expected_answer else None
        graph_hit = expected_answer.lower() in graph_context.lower() if expected_answer else None
        return {
            "question": question,
            "seed_entity": seed,
            "flat_rag_docs": flat_docs,
            "flat_rag_hit": flat_hit,
            "graph_visited_nodes": sub["visited_nodes"],
            "graph_edges": sub["traversed_edges"],
            "graph_rag_hit": graph_hit,
        }

    def run_benchmark(self) -> dict[str, Any]:
        flat_hits = 0
        graph_hits = 0
        rows: list[dict[str, Any]] = []
        for q in MULTI_HOP_QUERIES:
            res = self.answer_query(q.question, expected_answer=q.expected_answer)
            if res["flat_rag_hit"]:
                flat_hits += 1
            if res["graph_rag_hit"]:
                graph_hits += 1
            rows.append(
                {
                    "query_id": q.query_id,
                    "question": q.question,
                    "expected": q.expected_answer,
                    "hops": q.required_hops,
                    "flat_rag_hit": res["flat_rag_hit"],
                    "graph_rag_hit": res["graph_rag_hit"],
                }
            )
        n = len(MULTI_HOP_QUERIES)
        return {
            "total_queries": n,
            "flat_rag_accuracy_pct": round((flat_hits / n) * 100.0, 1),
            "graph_rag_accuracy_pct": round((graph_hits / n) * 100.0, 1),
            "nodes": len(self.kg.nodes),
            "edges": len(self.kg.edges),
            "rows": rows,
        }
