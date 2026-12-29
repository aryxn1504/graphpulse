"""Interconnected architecture corpus & multi-hop QA ground truth for Flat RAG vs. GraphRAG."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DocNode:
    doc_id: str
    title: str
    text: str
    triples: tuple[tuple[str, str, str], ...]


CORPUS: list[DocNode] = [
    DocNode(
        "doc-prguard",
        "PRGuard Architecture",
        "PRGuard verifies GitHub HMAC-SHA256 webhooks and enqueues pull-request diff jobs onto BullMQ.",
        (("PRGuard", "USES_QUEUE", "BullMQ"), ("PRGuard", "VERIFIES", "HMAC-SHA256")),
    ),
    DocNode(
        "doc-bullmq",
        "BullMQ Worker Layer",
        "BullMQ coordinates distributed job retries and dead-letter queues backed by Redis 7.",
        (("BullMQ", "BACKED_BY", "Redis 7"),),
    ),
    DocNode(
        "doc-redis7",
        "Redis 7 Persistence",
        "Redis 7 runs AOF persistence with sub-millisecond in-memory eviction policies.",
        (("Redis 7", "USES_PERSISTENCE", "AOF"),),
    ),
    DocNode(
        "doc-logsentinel",
        "LogSentinel Ingestion",
        "LogSentinel ingests live structured application events over Redis Streams and scores windows with Isolation Forest.",
        (("LogSentinel", "INGESTS_VIA", "Redis Streams"), ("LogSentinel", "USES_MODEL", "Isolation Forest")),
    ),
    DocNode(
        "doc-streams",
        "Telemetry Storage",
        "Processed anomaly windows from Redis Streams and Drain templates are persisted into TimescaleDB hypertables.",
        (("Redis Streams", "PERSISTS_TO", "TimescaleDB"), ("LogSentinel", "MINES_TEMPLATES", "Drain")),
    ),
    DocNode(
        "doc-docpulse",
        "DocPulse Retrieval",
        "DocPulse fuses BM25Okapi lexical scores with all-MiniLM-L6-v2 embeddings using Reciprocal Rank Fusion.",
        (("DocPulse", "USES_DENSE", "all-MiniLM-L6-v2"), ("DocPulse", "FUSES_WITH", "RRF")),
    ),
    DocNode(
        "doc-minilm",
        "MiniLM Spec",
        "all-MiniLM-L6-v2 outputs 384-dimensional normalized embeddings hosted on Render.",
        (("all-MiniLM-L6-v2", "OUTPUTS_DIM", "384-dim"), ("DocPulse", "HOSTED_ON", "Render")),
    ),
    DocNode(
        "doc-driftwatch",
        "DriftWatch Serving",
        "DriftWatch monitors scikit-learn RandomForest models using PSI and two-sample KS tests.",
        (("DriftWatch", "MONITORS", "RandomForest"), ("DriftWatch", "DETECTS_WITH", "PSI + KS")),
    ),
    DocNode(
        "doc-rf",
        "Model Registry",
        "Promoted RandomForest challengers are stored in the SQLite + PostgreSQL Model Registry with one-click rollback.",
        (("RandomForest", "STORED_IN", "Model Registry"),),
    ),
    DocNode(
        "doc-sighttrack",
        "SightTrack Vision",
        "SightTrack pairs ByteTrack two-stage IoU association with OpenCV Gaussian Turbo heatmaps over WebSockets.",
        (("SightTrack", "TRACKS_WITH", "ByteTrack"), ("SightTrack", "RENDERS", "Turbo Heatmap")),
    ),
]


@dataclass(frozen=True)
class MultiHopQuery:
    query_id: str
    question: str
    expected_answer: str
    required_hops: int
    seed_entity: str


MULTI_HOP_QUERIES: list[MultiHopQuery] = [
    MultiHopQuery(
        "q-prguard-store",
        "Which in-memory store backs the queue used by PRGuard?",
        "Redis 7",
        2,
        "PRGuard",
    ),
    MultiHopQuery(
        "q-prguard-aof",
        "Which persistence mode is used by the backend of PRGuard's job queue?",
        "AOF",
        3,
        "PRGuard",
    ),
    MultiHopQuery(
        "q-logsentinel-tsdb",
        "Which database stores processed anomaly windows ingested via LogSentinel's stream?",
        "TimescaleDB",
        2,
        "LogSentinel",
    ),
    MultiHopQuery(
        "q-docpulse-dim",
        "What embedding dimension does DocPulse's dense retriever output?",
        "384-dim",
        2,
        "DocPulse",
    ),
    MultiHopQuery(
        "q-driftwatch-reg",
        "Where are promoted models monitored by DriftWatch stored for rollback?",
        "Model Registry",
        2,
        "DriftWatch",
    ),
    MultiHopQuery(
        "q-docpulse-host",
        "Which cloud platform hosts DocPulse?",
        "Render",
        1,
        "DocPulse",
    ),
    MultiHopQuery(
        "q-sighttrack-heat",
        "What visualization overlay does SightTrack render alongside ByteTrack?",
        "Turbo Heatmap",
        1,
        "SightTrack",
    ),
    MultiHopQuery(
        "q-logsentinel-model",
        "Which anomaly detection algorithm does LogSentinel run?",
        "Isolation Forest",
        1,
        "LogSentinel",
    ),
]
