"""Deterministic rule-based extraction.

This module stands in for an LLM extraction call. A production system would
send each message batch to a model together with the schema (entity types,
edge types, and the field descriptions from schema.py) and ask it to return
structured candidates. Here we use keyword/regex patterns instead so the
whole pipeline runs offline and reproducibly.

The pipeline stages implemented here:
  1. entity extraction against the declared types
  2. entity resolution (alias normalization, e.g. "the Nexus project" -> "Nexus")
  3. fact extraction into typed edges
  4. constraint enforcement: candidates whose endpoint types are not allowed
     by SOURCE_TARGET_CONSTRAINTS are dropped and logged
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from schema import SOURCE_TARGET_CONSTRAINTS


# ---------------------------------------------------------------------------
# Input / output records
# ---------------------------------------------------------------------------

@dataclass
class Message:
    """A single conversational message with its event time."""

    speaker: str
    text: str
    event_time: datetime


@dataclass
class ExtractedEntity:
    """A typed entity candidate produced by extraction."""

    entity_type: str
    name: str
    attrs: Dict[str, str] = field(default_factory=dict)


@dataclass
class ExtractedFact:
    """A typed edge candidate that passed the endpoint-type constraints."""

    edge_type: str
    source_type: str
    source_name: str
    target_type: str
    target_name: str
    attrs: Dict[str, str]
    event_time: datetime


@dataclass
class ExtractionResult:
    entities: List[ExtractedEntity]
    facts: List[ExtractedFact]
    rejected: List[str]  # log lines for constraint-rejected candidates


# ---------------------------------------------------------------------------
# Entity resolution: normalization + alias table
# ---------------------------------------------------------------------------

ALIAS_TABLE: Dict[str, str] = {
    "the nexus project": "Nexus",
    "nexus project": "Nexus",
    "nexus": "Nexus",
    "project atlas": "Atlas",
    "atlas project": "Atlas",
    "atlas": "Atlas",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "python": "Python",
    "docker": "Docker",
    "typescript": "TypeScript",
    "alice": "Alice",
    "alex": "Alex",
}

LEADING_ARTICLES = ("the ", "a ", "an ")

TECH_CATEGORIES: Dict[str, str] = {
    "Python": "programming language",
    "TypeScript": "programming language",
    "Docker": "container platform",
    "PostgreSQL": "relational database",
}


def resolve_name(raw: str) -> str:
    """Normalize a raw mention to a canonical entity name.

    Lowercase, strip punctuation and leading articles, then consult the alias
    table. Unknown names fall back to their stripped original form.
    """
    s = raw.strip().strip(".,!?;:").strip()
    low = s.lower()
    for article in LEADING_ARTICLES:
        if low.startswith(article):
            s = s[len(article):]
            low = low[len(article):]
            break
    if low in ALIAS_TABLE:
        return ALIAS_TABLE[low]
    return s


# ---------------------------------------------------------------------------
# Rule patterns (each stands in for one extraction instruction to an LLM)
# ---------------------------------------------------------------------------

MANAGES_RE = re.compile(r"(?P<user>\w+) manages (?P<project>.+?)\.?$", re.IGNORECASE)
MOVED_RE = re.compile(
    r"(?P<user>\w+) moved from (?P<old>[\w ]+?) to (?P<new>[\w ]+?)\.?$",
    re.IGNORECASE,
)
WORKS_ON_RE = re.compile(r"(?P<user>\w+) works on (?P<project>.+?)\.?$", re.IGNORECASE)
RUNS_ON_RE = re.compile(
    r"(?P<project>[\w ]+?) runs on (?P<tech>\w+)", re.IGNORECASE
)
USES_RE = re.compile(
    r"(?P<user>\w+) uses (?P<tech>\w+)(?: at (?P<level>\w+) level)?",
    re.IGNORECASE,
)
OUTAGE_RE = re.compile(
    r"(?P<tech>\w+) had (?:a |an )?(?P<sev>major |minor )?outage on (?P<day>\w+)",
    re.IGNORECASE,
)


class RuleBasedExtractor:
    """Keyword/regex extractor honoring the declared schema.

    Tracks the entity type first assigned to each canonical name so that a
    later, sloppier pattern match cannot silently retype an entity -- and so
    that endpoint-type constraints can be checked before a fact is emitted.
    """

    def __init__(self) -> None:
        self.known_types: Dict[str, str] = {}  # canonical name -> entity type

    # -- public API ---------------------------------------------------------

    def extract(self, messages: List[Message]) -> ExtractionResult:
        result = ExtractionResult(entities=[], facts=[], rejected=[])
        for msg in messages:
            self._process(msg, result)
        return result

    # -- internals ----------------------------------------------------------

    def _entity(
        self,
        result: ExtractionResult,
        proposed_type: str,
        raw_name: str,
        **attrs: Optional[str],
    ) -> Tuple[str, str]:
        """Resolve a mention, register its type, and emit an entity candidate.

        Returns (actual_entity_type, canonical_name). The first type assigned
        to a name wins; later patterns cannot retype it.
        """
        canonical = resolve_name(raw_name)
        actual_type = self.known_types.setdefault(canonical, proposed_type)
        clean_attrs = {k: v for k, v in attrs.items() if v is not None}
        if actual_type == "Technology" and "category" not in clean_attrs:
            category = TECH_CATEGORIES.get(canonical)
            if category is not None:
                clean_attrs["category"] = category
        result.entities.append(
            ExtractedEntity(entity_type=actual_type, name=canonical, attrs=clean_attrs)
        )
        return actual_type, canonical

    def _fact(
        self,
        result: ExtractionResult,
        edge_type: str,
        source: Tuple[str, str],
        target: Tuple[str, str],
        attrs: Dict[str, str],
        event_time: datetime,
    ) -> None:
        """Emit a fact candidate if its endpoint types satisfy the schema."""
        src_type, src_name = source
        tgt_type, tgt_name = target
        allowed = SOURCE_TARGET_CONSTRAINTS.get(edge_type, [])
        if (src_type, tgt_type) not in allowed:
            result.rejected.append(
                f"REJECTED {edge_type} {src_name}({src_type}) -> "
                f"{tgt_name}({tgt_type}): endpoint types not allowed "
                f"(allowed: {allowed})"
            )
            return
        result.facts.append(
            ExtractedFact(
                edge_type=edge_type,
                source_type=src_type,
                source_name=src_name,
                target_type=tgt_type,
                target_name=tgt_name,
                attrs={k: v for k, v in attrs.items() if v is not None},
                event_time=event_time,
            )
        )

    def _process(self, msg: Message, result: ExtractionResult) -> None:
        text = msg.text
        t = msg.event_time

        m = MOVED_RE.search(text)
        if m:
            user = self._entity(result, "User", m.group("user"))
            self._entity(result, "Project", m.group("old"))
            new_project = self._entity(result, "Project", m.group("new"))
            self._fact(
                result, "WORKS_ON", user, new_project, {"role": "contributor"}, t
            )
            return

        m = MANAGES_RE.search(text)
        if m:
            user = self._entity(result, "User", m.group("user"), role="manager")
            project = self._entity(
                result, "Project", m.group("project"), status="active"
            )
            self._fact(result, "WORKS_ON", user, project, {"role": "manager"}, t)
            return

        m = WORKS_ON_RE.search(text)
        if m:
            user = self._entity(result, "User", m.group("user"))
            project = self._entity(
                result, "Project", m.group("project"), status="active"
            )
            self._fact(
                result, "WORKS_ON", user, project, {"role": "contributor"}, t
            )
            return

        m = OUTAGE_RE.search(text)
        if m:
            tech = self._entity(result, "Technology", m.group("tech"))
            severity = (m.group("sev") or "unspecified").strip()
            day = m.group("day")
            incident = self._entity(
                result,
                "Incident",
                f"{tech[1]} outage",
                severity=severity,
                day=day,
            )
            self._fact(
                result, "AFFECTED_BY", tech, incident, {"impact": "service outage"}, t
            )
            return

        m = RUNS_ON_RE.search(text)
        if m:
            project = self._entity(result, "Project", m.group("project"))
            tech = self._entity(result, "Technology", m.group("tech"))
            self._fact(
                result, "RUNS_ON", project, tech, {"criticality": "primary"}, t
            )
            return

        m = USES_RE.search(text)
        if m:
            user = self._entity(result, "User", m.group("user"))
            # Propose Technology; if the name is already known under another
            # type (e.g. a Project), the constraint check below rejects it.
            tech = self._entity(result, "Technology", m.group("tech"))
            self._fact(
                result,
                "USES_TECHNOLOGY",
                user,
                tech,
                {"proficiency": m.group("level")},
                t,
            )
            return
