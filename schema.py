"""Typed schema for the memory graph.

Entity and edge types are declared up front as Pydantic models. The field
descriptions serve double duty: they document the schema for humans, and they
are exactly the kind of guidance a real LLM extractor would receive in its
extraction prompt. Without a declared schema, an extractor invents its own
structure and you end up with generic "Topic" nodes and "RELATES_TO" edges
that cannot be queried.

A "10/10/10" guardrail keeps the schema small and queryable:
at most 10 entity types, 10 edge types, and 10 declared fields per model.
"""

from __future__ import annotations

from typing import ClassVar, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel, Field

MAX_ENTITY_TYPES = 10
MAX_EDGE_TYPES = 10
MAX_FIELDS_PER_MODEL = 10


# ---------------------------------------------------------------------------
# Entity types (nodes)
# ---------------------------------------------------------------------------

class EntityModel(BaseModel):
    """Base class for all entity (node) types. Subclasses self-register."""

    registry: ClassVar[Dict[str, Type["EntityModel"]]] = {}

    name: str = Field(description="Canonical display name of the entity.")

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        EntityModel.registry[cls.__name__] = cls


class User(EntityModel):
    """A person who appears in the conversation."""

    role: Optional[str] = Field(
        default=None,
        description="Job function of the person, e.g. 'manager' or 'engineer'.",
    )
    team: Optional[str] = Field(
        default=None,
        description="Team or department the person belongs to, if mentioned.",
    )


class Project(EntityModel):
    """A named initiative or codebase that people work on."""

    status: Optional[str] = Field(
        default=None,
        description="Lifecycle state of the project, e.g. 'active' or 'archived'.",
    )
    project_type: Optional[str] = Field(
        default=None,
        description="Kind of project, e.g. 'internal tool' or 'customer facing'.",
    )


class Technology(EntityModel):
    """A tool, language, database, or platform."""

    category: Optional[str] = Field(
        default=None,
        description=(
            "What kind of technology this is, e.g. 'programming language', "
            "'relational database', or 'container platform'."
        ),
    )


class Incident(EntityModel):
    """An operational event such as an outage or degradation."""

    severity: Optional[str] = Field(
        default=None,
        description="How bad the incident was, e.g. 'minor' or 'major'.",
    )
    day: Optional[str] = Field(
        default=None,
        description="Day the incident occurred as stated in conversation, e.g. 'Tuesday'.",
    )


# ---------------------------------------------------------------------------
# Edge types (typed facts between entities)
# ---------------------------------------------------------------------------

class EdgeModel(BaseModel):
    """Base class for all edge (fact) types. Subclasses self-register.

    Concrete subclasses declare the attributes a fact of that type may carry.
    """

    registry: ClassVar[Dict[str, Type["EdgeModel"]]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        EdgeModel.registry[cls.__name__] = cls


class WORKS_ON(EdgeModel):
    """A user is currently assigned to a project."""

    role: Optional[str] = Field(
        default=None,
        description="Capacity in which the user works on the project, e.g. 'manager'.",
    )


class USES_TECHNOLOGY(EdgeModel):
    """A user has hands-on experience with a technology."""

    proficiency: Optional[str] = Field(
        default=None,
        description="Skill level, e.g. 'beginner', 'intermediate', 'advanced'.",
    )


class RUNS_ON(EdgeModel):
    """A project depends on a technology at runtime."""

    criticality: Optional[str] = Field(
        default=None,
        description="How central the dependency is, e.g. 'primary' or 'secondary'.",
    )


class AFFECTED_BY(EdgeModel):
    """A technology was impacted by an incident."""

    impact: Optional[str] = Field(
        default=None,
        description="Nature of the impact, e.g. 'service outage' or 'degraded latency'.",
    )


# Allowed (source_entity_type, target_entity_type) pairs per edge type.
# Extraction candidates whose endpoints fall outside these pairs are dropped.
SOURCE_TARGET_CONSTRAINTS: Dict[str, List[Tuple[str, str]]] = {
    "WORKS_ON": [("User", "Project")],
    "USES_TECHNOLOGY": [("User", "Technology")],
    "RUNS_ON": [("Project", "Technology")],
    "AFFECTED_BY": [("Technology", "Incident")],
}

# Edge types where a source node may hold only ONE currently-valid edge.
# A new fact of this type for the same source invalidates the old edge.
EXCLUSIVE_EDGE_TYPES = {"WORKS_ON"}


# ---------------------------------------------------------------------------
# Schema validation: the 10/10/10 guardrail
# ---------------------------------------------------------------------------

def validate_schema() -> None:
    """Enforce the 10/10/10 rule and internal consistency.

    Raises ValueError if there are more than MAX_ENTITY_TYPES entity types,
    more than MAX_EDGE_TYPES edge types, more than MAX_FIELDS_PER_MODEL
    declared fields on any model, or an edge type without constraints.
    """
    if len(EntityModel.registry) > MAX_ENTITY_TYPES:
        raise ValueError(
            f"Schema declares {len(EntityModel.registry)} entity types; "
            f"the guardrail allows at most {MAX_ENTITY_TYPES}."
        )
    if len(EdgeModel.registry) > MAX_EDGE_TYPES:
        raise ValueError(
            f"Schema declares {len(EdgeModel.registry)} edge types; "
            f"the guardrail allows at most {MAX_EDGE_TYPES}."
        )
    all_models: List[Type[BaseModel]] = list(EntityModel.registry.values()) + list(
        EdgeModel.registry.values()
    )
    for model in all_models:
        n_fields = len(model.model_fields)
        if n_fields > MAX_FIELDS_PER_MODEL:
            raise ValueError(
                f"Model {model.__name__} declares {n_fields} fields; "
                f"the guardrail allows at most {MAX_FIELDS_PER_MODEL}."
            )
    for edge_name in EdgeModel.registry:
        if edge_name not in SOURCE_TARGET_CONSTRAINTS:
            raise ValueError(
                f"Edge type {edge_name} has no SOURCE_TARGET_CONSTRAINTS entry."
            )
    for edge_name, pairs in SOURCE_TARGET_CONSTRAINTS.items():
        for src, tgt in pairs:
            if src not in EntityModel.registry or tgt not in EntityModel.registry:
                raise ValueError(
                    f"Constraint for {edge_name} references unknown entity "
                    f"type in pair ({src}, {tgt})."
                )


def schema_summary() -> str:
    """Human-readable overview of the declared schema."""
    lines: List[str] = []
    lines.append(
        f"Entity types ({len(EntityModel.registry)}/{MAX_ENTITY_TYPES}):"
    )
    for ename, ecls in EntityModel.registry.items():
        field_bits = []
        for fname, finfo in ecls.model_fields.items():
            desc = finfo.description or ""
            field_bits.append(f"    .{fname}: {desc}")
        lines.append(f"  {ename}")
        lines.extend(field_bits)
    lines.append("")
    lines.append(f"Edge types ({len(EdgeModel.registry)}/{MAX_EDGE_TYPES}):")
    for gname, gcls in EdgeModel.registry.items():
        pairs = SOURCE_TARGET_CONSTRAINTS.get(gname, [])
        pair_str = ", ".join(f"{s} -> {t}" for s, t in pairs)
        attr_str = ", ".join(gcls.model_fields.keys()) or "(no attributes)"
        lines.append(f"  {gname}: {pair_str}  attrs: {attr_str}")
    return "\n".join(lines)


# Fail fast: an invalid schema should never be silently used.
validate_schema()
