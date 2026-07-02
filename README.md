# typed-memory-graph

A small, fully offline demonstration of **schema-first knowledge-graph memory**
for agents, contrasted with flat similarity retrieval. The architecture mirrors
the design of [Graphiti](https://github.com/getzep/graphiti), Zep's open-source
temporal knowledge-graph engine, condensed into a few hundred lines of
dependency-light Python (Pydantic v2 only).

## Why flat retrieval fails multi-hop questions

Consider: *"Was Alice's project affected by Tuesday's outage?"*

Answering requires three chained facts:

1. Alice manages Project Atlas
2. Atlas runs on PostgreSQL
3. PostgreSQL had an outage on Tuesday

Similarity search scores chunks by closeness to the question. Facts 1 and 3
share words with the question ("Alice", "project", "Tuesday", "outage") and
surface easily. Fact 2 — the **bridge** — shares nothing with the question, so
it scores near zero and never makes the top-k. The retriever hands back two
endpoints with no way to connect them.

Knowledge-graph memory stores entities as typed nodes and facts as typed edges,
so the same question becomes a graph traversal:

```
User -[WORKS_ON]-> Project -[RUNS_ON]-> Technology -[AFFECTED_BY]-> Incident
```

The bridge fact is just the second hop.

## Why the schema comes first

If an LLM extractor is allowed to invent its own structure, it produces
whatever labels feel locally plausible: generic `Topic` nodes, `RELATES_TO`
edges, a different shape for every batch. That graph cannot be queried,
because a query has to name the types it traverses. **The memory is only as
good as its schema**, so this project declares the schema up front with
Pydantic models:

- **Entity types** (`User`, `Project`, `Technology`, `Incident`) with typed
  optional fields whose `Field(description=...)` strings double as extractor
  guidance — they are precisely the text a real LLM extractor would receive in
  its prompt to decide what belongs in each field.
- **Edge types** (`WORKS_ON`, `USES_TECHNOLOGY`, `RUNS_ON`, `AFFECTED_BY`)
  with typed attributes plus explicit **source/target constraints**
  (`SOURCE_TARGET_CONSTRAINTS`): a `USES_TECHNOLOGY` edge may only run
  `User -> Technology`. Extraction candidates that violate the constraints are
  dropped and logged, never stored.

### The 10/10/10 guardrail

`validate_schema()` enforces at most **10 entity types, 10 edge types, and 10
fields per model**, raising `ValueError` past any limit. The practical advice
baked into the cap: start with 3-4 entity types and 3-4 edge types that cover
roughly 80% of your domain, and grow only when queries demand it. A sprawling
schema degrades extraction quality and makes traversal paths ambiguous —
exactly the failure the schema exists to prevent.

## Bi-temporal invalidation

Every edge carries two timelines:

- **Event time**: `valid_from` / `valid_to` — when the fact held in the world
  (`valid_to = None` means "still true").
- **Ingest time**: `ingested_at` — when the system learned it.

When a new fact contradicts an old one (e.g. a `WORKS_ON` edge arrives for a
user who already has a valid `WORKS_ON` edge to a *different* project), the old
edge is **invalidated** — its `valid_to` is set to the new fact's event time —
never deleted. That gives two query modes:

- `current_edges()` — query **"now"**: only currently valid facts.
- `edges_as_of(timestamp)` — reconstruct **"then"**: the world as it stood at
  any past moment, superseded facts included.

## The extractor is a deterministic stand-in

`extractor.py` uses keyword/regex rules so everything runs offline and
reproducibly. In a production system, `RuleBasedExtractor.extract()` is where
an LLM extraction call would plug in: send each message batch to a model along
with the schema (entity types, edge types, field descriptions, endpoint
constraints) and parse its structured output into the same `ExtractedEntity` /
`ExtractedFact` records. An environment variable such as `ANTHROPIC_API_KEY`
would gate that future hook; nothing in this repo requires it.

## Code Map

| File | Purpose |
|---|---|
| `schema.py` | Pydantic entity/edge models with self-registering bases, `SOURCE_TARGET_CONSTRAINTS`, exclusive edge types, and the `validate_schema()` 10/10/10 guardrail |
| `extractor.py` | Deterministic rule-based extraction: `Message` input, alias normalization (`resolve_name` + alias table), typed candidates, constraint-based rejection with logging |
| `graph.py` | `MemoryGraph` store: node upsert with attribute merge, fact resolution via bi-temporal invalidation, and queries `current_edges`, `edges_as_of`, `neighbors`, `multi_hop` |
| `retrieval.py` | `naive_chunk_search` (flat keyword-overlap baseline), `graph_answer` (typed multi-hop traversal with evidence chain), `render_context` (prompt-ready fact block) |
| `demo.py` | Entry point: two-batch ingestion, constraint rejection, invalidation, naive-vs-graph comparison, as-of queries, rendered context |
| `requirements.txt` | Single dependency: pydantic |

## Pipeline

```mermaid
flowchart TD
    M[Conversation messages] --> E[Extractor - schema-constrained,<br/>rule-based stand-in for an LLM]
    E --> ER[Entity resolution<br/>alias normalization]
    ER --> FE[Fact extraction into typed edges]
    FE --> CC{Endpoint types allowed by<br/>SOURCE_TARGET_CONSTRAINTS?}
    CC -- no --> REJ[Dropped and logged]
    CC -- yes --> FR[Fact resolution:<br/>contradiction invalidates old edge]
    FR --> G[(Bi-temporal graph store<br/>valid_from / valid_to / ingested_at)]
    G --> T[Multi-hop traversal answers<br/>with evidence chains]
    G --> CT[Rendered context template<br/>typed, temporally annotated facts]

    M -. failing alternative .-> N[Naive chunk search<br/>keyword / similarity overlap]
    N -. misses the bridge fact .-> X[Endpoints only,<br/>chain cannot be completed]
```

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

No network access, no API keys, no model downloads.

### Sample output (excerpt)

```
--- naive chunk retrieval (flat keyword/similarity stand-in) ---
  score=2  'Alice manages Project Atlas.'
  score=2  'PostgreSQL had a major outage on Tuesday.'
  score=1  'Alex works on the Nexus project.'
  MISSING bridge fact: 'Atlas runs on PostgreSQL.' shares no keywords with the
  question, so flat retrieval surfaces only the endpoints and
  the chain cannot be completed.

--- graph traversal (typed multi-hop) ---
Chain 1: YES -- traversal reaches Incident:PostgreSQL outage
  hop 1: (WORKS_ON) Alice -> Atlas {role: manager} [valid: 2000-01-03 09:00 -> present]
  hop 2: (RUNS_ON) Atlas -> PostgreSQL {criticality: primary} [valid: 2000-01-03 09:00 -> present]
  hop 3: (AFFECTED_BY) PostgreSQL -> PostgreSQL outage {impact: service outage} [valid: 2000-01-04 14:30 -> present]
  endpoint detail: {'severity': 'major', 'day': 'Tuesday'}
```

The demo also shows a constraint-rejected candidate ("Alice uses Atlas" parses
as `USES_TECHNOLOGY` but `User -> Project` is not an allowed endpoint pair), an
invalidation event when Alex moves from Nexus to Atlas, an as-of query that
reconstructs the pre-move assignments, and the full rendered context block.
