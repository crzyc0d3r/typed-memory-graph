"""Bi-temporal typed memory graph store.

Nodes are Pydantic entity instances keyed by (entity_type, canonical_name).
Edges are typed fact records carrying two timelines:

  * event time:   valid_from / valid_to  -- when the fact was true in the world
                  (valid_to is None while the fact still holds)
  * ingest time:  ingested_at            -- when the system learned the fact

Fact resolution never deletes: when a new fact contradicts an existing one
(for exclusive edge types such as WORKS_ON), the old edge is invalidated by
setting its valid_to. History stays queryable via edges_as_of().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from extractor import ExtractedEntity, ExtractedFact
from schema import EdgeModel, EntityModel, EXCLUSIVE_EDGE_TYPES

Key = Tuple[str, str]  # (entity_type, canonical_name)


@dataclass
class Edge:
    """A typed, bi-temporally annotated fact between two nodes."""

    edge_type: str
    source_key: Key
    target_key: Key
    attrs: Dict[str, str] = field(default_factory=dict)
    valid_from: Optional[datetime] = None
    valid_to: Optional[datetime] = None  # None = still valid
    ingested_at: Optional[datetime] = None

    def is_valid_now(self) -> bool:
        return self.valid_to is None

    def is_valid_at(self, ts: datetime) -> bool:
        if self.valid_from is not None and self.valid_from > ts:
            return False
        if self.valid_to is not None and self.valid_to <= ts:
            return False
        return True


class MemoryGraph:
    """In-memory typed knowledge graph with bi-temporal edges."""

    def __init__(self) -> None:
        self.nodes: Dict[Key, EntityModel] = {}
        self.edges: List[Edge] = []

    # -- ingestion ----------------------------------------------------------

    def ingest(
        self,
        entities: List[ExtractedEntity],
        facts: List[ExtractedFact],
        ingested_at: Optional[datetime] = None,
    ) -> List[str]:
        """Upsert entities, then resolve and add facts. Returns log lines."""
        log: List[str] = []
        stamp = ingested_at or datetime.now()
        for ent in entities:
            self._upsert_entity(ent, log)
        for fact in sorted(facts, key=lambda f: f.event_time):
            self._add_fact(fact, stamp, log)
        return log

    def _upsert_entity(self, ent: ExtractedEntity, log: List[str]) -> None:
        key: Key = (ent.entity_type, ent.name)
        model_cls = EntityModel.registry[ent.entity_type]
        existing = self.nodes.get(key)
        if existing is None:
            self.nodes[key] = model_cls(name=ent.name, **ent.attrs)
            log.append(f"+ node   {key[0]}:{key[1]} {ent.attrs or ''}".rstrip())
        else:
            # Merge: fill attributes we did not know yet; never blank a value.
            for attr_name, value in ent.attrs.items():
                if value is not None and getattr(existing, attr_name, None) is None:
                    setattr(existing, attr_name, value)
                    log.append(
                        f"~ node   {key[0]}:{key[1]} learned {attr_name}={value}"
                    )

    def _add_fact(
        self, fact: ExtractedFact, ingested_at: datetime, log: List[str]
    ) -> None:
        src_key: Key = (fact.source_type, fact.source_name)
        tgt_key: Key = (fact.target_type, fact.target_name)

        # Validate attributes against the declared edge model.
        edge_cls = EdgeModel.registry[fact.edge_type]
        attrs = edge_cls(**fact.attrs).model_dump(exclude_none=True)

        # Duplicate: identical currently-valid fact -> merge attrs, skip.
        for existing in self.edges:
            if (
                existing.edge_type == fact.edge_type
                and existing.source_key == src_key
                and existing.target_key == tgt_key
                and existing.is_valid_now()
            ):
                existing.attrs.update(attrs)
                log.append(
                    f"= edge   ({fact.edge_type}) {src_key[1]} -> {tgt_key[1]} "
                    f"already valid; attrs merged"
                )
                return

        # Fact resolution: an exclusive edge type contradicts any other
        # currently-valid edge from the same source. Invalidate, never delete.
        if fact.edge_type in EXCLUSIVE_EDGE_TYPES:
            for existing in self.edges:
                if (
                    existing.edge_type == fact.edge_type
                    and existing.source_key == src_key
                    and existing.target_key != tgt_key
                    and existing.is_valid_now()
                ):
                    existing.valid_to = fact.event_time
                    log.append(
                        f"! edge   ({fact.edge_type}) {src_key[1]} -> "
                        f"{existing.target_key[1]} INVALIDATED at "
                        f"{fact.event_time:%Y-%m-%d %H:%M} (superseded, kept in history)"
                    )

        self.edges.append(
            Edge(
                edge_type=fact.edge_type,
                source_key=src_key,
                target_key=tgt_key,
                attrs=attrs,
                valid_from=fact.event_time,
                valid_to=None,
                ingested_at=ingested_at,
            )
        )
        log.append(
            f"+ edge   ({fact.edge_type}) {src_key[1]} -> {tgt_key[1]} {attrs or ''}".rstrip()
        )

    # -- queries ------------------------------------------------------------

    def current_edges(self, edge_type: Optional[str] = None) -> List[Edge]:
        """Edges that are still valid (valid_to is None)."""
        return [
            e
            for e in self.edges
            if e.is_valid_now() and (edge_type is None or e.edge_type == edge_type)
        ]

    def edges_as_of(
        self, ts: datetime, edge_type: Optional[str] = None
    ) -> List[Edge]:
        """Reconstruct the world as it was at event time ts."""
        return [
            e
            for e in self.edges
            if e.is_valid_at(ts) and (edge_type is None or e.edge_type == edge_type)
        ]

    def neighbors(self, key: Key, edge_type: Optional[str] = None) -> List[Key]:
        """Target keys of currently-valid edges leaving `key`."""
        return [
            e.target_key for e in self.current_edges(edge_type) if e.source_key == key
        ]

    def multi_hop(self, start_key: Key, path: List[str]) -> List[List[Edge]]:
        """Follow a sequence of edge types from start_key.

        Returns every complete traversal chain as a list of the edges walked,
        which doubles as the evidence trail for the answer.
        """
        chains: List[List[Edge]] = [[]]
        for edge_type in path:
            extended: List[List[Edge]] = []
            for chain in chains:
                end = chain[-1].target_key if chain else start_key
                for edge in self.current_edges(edge_type):
                    if edge.source_key == end:
                        extended.append(chain + [edge])
            chains = extended
            if not chains:
                return []
        return chains
