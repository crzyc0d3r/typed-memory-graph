"""End-to-end demo: schema-first knowledge-graph memory vs flat retrieval.

Run with:  python demo.py
"""

from __future__ import annotations

from datetime import datetime

from extractor import Message, RuleBasedExtractor
from graph import MemoryGraph
from retrieval import graph_answer, naive_chunk_search, render_context
from schema import validate_schema, schema_summary


def banner(title: str) -> None:
    print()
    print("=" * 68)
    print(title)
    print("=" * 68)


def main() -> None:
    # Synthetic event times (any calendar; only their ordering matters).
    t_monday = datetime(2000, 1, 3, 9, 0)
    t_tuesday = datetime(2000, 1, 4, 14, 30)   # the outage
    t_batch1_ingest = datetime(2000, 1, 4, 18, 0)
    t_as_of = datetime(2000, 1, 5, 12, 0)      # between the two batches
    t_move = datetime(2000, 1, 10, 9, 0)       # Alex changes projects
    t_batch2_ingest = datetime(2000, 1, 10, 10, 0)

    batch1 = [
        Message("alice", "Alice manages Project Atlas.", t_monday),
        Message("alice", "Atlas runs on PostgreSQL.", t_monday),
        Message("alex", "Alex works on the Nexus project.", t_monday),
        Message("alex", "Alex uses Python at advanced level.", t_monday),
        Message("alex", "Alex uses Docker at advanced level.", t_monday),
        Message("alex", "Alex uses TypeScript at intermediate level.", t_monday),
        Message("alice", "Alice uses Atlas daily for sprint planning.", t_monday),
        Message("ops-bot", "PostgreSQL had a major outage on Tuesday.", t_tuesday),
    ]
    batch2 = [
        Message("alex", "Alex moved from Nexus to Atlas.", t_move),
    ]
    transcript_chunks = [m.text for m in batch1 + batch2]

    # ----- (a) schema summary + 10/10/10 check -----------------------------
    banner("(a) DECLARED SCHEMA + 10/10/10 GUARDRAIL")
    validate_schema()  # raises ValueError if the guardrail is violated
    print("10/10/10 check passed: <=10 entity types, <=10 edge types, "
          "<=10 fields per model.")
    print()
    print(schema_summary())

    # ----- (b) ingestion ----------------------------------------------------
    banner("(b) INGESTION (extraction -> resolution -> bi-temporal store)")
    extractor = RuleBasedExtractor()
    graph = MemoryGraph()

    print("--- batch 1 ---")
    result1 = extractor.extract(batch1)
    for line in result1.rejected:
        print(f"! reject {line}")
    for line in graph.ingest(result1.entities, result1.facts, t_batch1_ingest):
        print(line)

    print()
    print("--- batch 2 (later event time) ---")
    result2 = extractor.extract(batch2)
    for line in result2.rejected:
        print(f"! reject {line}")
    for line in graph.ingest(result2.entities, result2.facts, t_batch2_ingest):
        print(line)

    # ----- (c) the multi-hop question, answered two ways --------------------
    question = "Was Alice's project affected by Tuesday's outage?"
    banner(f"(c) MULTI-HOP QUESTION: {question}")

    print("--- naive chunk retrieval (flat keyword/similarity stand-in) ---")
    hits = naive_chunk_search(question, transcript_chunks, top_k=3)
    for score, chunk in hits:
        print(f"  score={score}  {chunk!r}")
    bridge = "Atlas runs on PostgreSQL."
    if all(chunk != bridge for _, chunk in hits):
        print(f"  MISSING bridge fact: {bridge!r} shares no keywords with the")
        print("  question, so flat retrieval surfaces only the endpoints and")
        print("  the chain cannot be completed.")

    print()
    print("--- graph traversal (typed multi-hop) ---")
    print(graph_answer(graph, "Alice", ["WORKS_ON", "RUNS_ON", "AFFECTED_BY"]))

    # ----- (d) bi-temporal demonstration ------------------------------------
    banner("(d) BI-TEMPORAL: who works on what, then vs now")
    print(f"As of {t_as_of:%Y-%m-%d %H:%M} (before batch 2):")
    for edge in graph.edges_as_of(t_as_of, edge_type="WORKS_ON"):
        print(f"  {edge.source_key[1]} -> {edge.target_key[1]} {edge.attrs}")
    print("Now (currently valid edges):")
    for edge in graph.current_edges(edge_type="WORKS_ON"):
        print(f"  {edge.source_key[1]} -> {edge.target_key[1]} {edge.attrs}")
    print("The superseded WORKS_ON edge was invalidated, not deleted, so the")
    print("as-of query can still reconstruct the earlier state of the world.")

    # ----- (e) rendered context template ------------------------------------
    banner("(e) PROMPT-READY CONTEXT TEMPLATE")
    print(render_context(graph))


if __name__ == "__main__":
    main()
