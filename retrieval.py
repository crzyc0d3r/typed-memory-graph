"""Two retrieval styles over the same conversation, side by side.

1. naive_chunk_search -- flat keyword-overlap retrieval over raw message
   texts, the stand-in for vector similarity search. It reliably finds the
   chunks that share words with the question (the endpoints) and reliably
   misses the bridge fact that shares none.

2. graph_answer -- an explicit typed traversal over the memory graph:
   User -[WORKS_ON]-> Project -[RUNS_ON]-> Technology -[AFFECTED_BY]-> Incident
   returning the full evidence chain.

Plus render_context, which assembles the graph into a prompt-ready block of
typed, temporally annotated facts.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import List, Optional, Tuple

from graph import Edge, MemoryGraph

STOPWORDS = {
    "a", "an", "and", "at", "by", "for", "from", "had", "has", "in", "is",
    "it", "of", "on", "or", "s", "the", "to", "was", "were", "with",
}


def _tokens(text: str) -> set:
    return {
        tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok not in STOPWORDS
    }


def naive_chunk_search(
    question: str, transcript_chunks: List[str], top_k: int = 3
) -> List[Tuple[int, str]]:
    """Keyword-overlap scoring over raw chunks; returns (score, chunk) pairs.

    Stands in for flat vector similarity search: chunks lexically close to
    the question rank high, but a bridge fact phrased with none of the
    question's words scores zero and never surfaces.
    """
    q_tokens = _tokens(question)
    scored = [(len(q_tokens & _tokens(chunk)), chunk) for chunk in transcript_chunks]
    scored = [pair for pair in scored if pair[0] > 0]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


def _fmt_ts(ts: Optional[datetime]) -> str:
    return ts.strftime("%Y-%m-%d %H:%M") if ts is not None else "?"


def _fmt_validity(edge: Edge) -> str:
    end = _fmt_ts(edge.valid_to) if edge.valid_to is not None else "present"
    return f"[valid: {_fmt_ts(edge.valid_from)} -> {end}]"


def _fmt_attrs(attrs: dict) -> str:
    if not attrs:
        return "{}"
    inner = ", ".join(f"{k}: {v}" for k, v in attrs.items())
    return "{" + inner + "}"


def format_edge(edge: Edge) -> str:
    return (
        f"({edge.edge_type}) {edge.source_key[1]} -> {edge.target_key[1]} "
        f"{_fmt_attrs(edge.attrs)} {_fmt_validity(edge)}"
    )


def graph_answer(
    graph: MemoryGraph,
    user_name: str,
    path: List[str],
) -> str:
    """Answer a multi-hop question by explicit typed traversal.

    Starts at the User node and follows the given edge-type path, returning
    the complete evidence chain for every successful traversal.
    """
    start_key = ("User", user_name)
    chains = graph.multi_hop(start_key, path)
    if not chains:
        return (
            f"No complete {' -> '.join(path)} chain found starting at "
            f"User:{user_name}."
        )
    lines: List[str] = []
    for i, chain in enumerate(chains, start=1):
        endpoint = chain[-1].target_key
        endpoint_node = graph.nodes.get(endpoint)
        lines.append(
            f"Chain {i}: YES -- traversal reaches {endpoint[0]}:{endpoint[1]}"
        )
        for hop, edge in enumerate(chain, start=1):
            lines.append(f"  hop {hop}: {format_edge(edge)}")
        if endpoint_node is not None:
            detail = endpoint_node.model_dump(exclude_none=True, exclude={"name"})
            if detail:
                lines.append(f"  endpoint detail: {detail}")
    return "\n".join(lines)


def render_context(
    graph: MemoryGraph,
    entity_types: Optional[List[str]] = None,
    edge_types: Optional[List[str]] = None,
) -> str:
    """Assemble a prompt-ready context block from the graph.

    Every fact line is typed and temporally annotated so a downstream model
    can reason about who/what/when without re-deriving structure from prose.
    """
    lines: List[str] = ["# MEMORY CONTEXT", "", "## Entities"]
    for (etype, name), node in sorted(graph.nodes.items()):
        if entity_types is not None and etype not in entity_types:
            continue
        attrs = node.model_dump(exclude_none=True, exclude={"name"})
        suffix = f" {_fmt_attrs(attrs)}" if attrs else ""
        lines.append(f"- {etype}: {name}{suffix}")
    lines.append("")
    lines.append("## Facts (typed, temporally annotated)")
    for edge in graph.edges:
        if edge_types is not None and edge.edge_type not in edge_types:
            continue
        lines.append(f"- {format_edge(edge)}")
    return "\n".join(lines)
