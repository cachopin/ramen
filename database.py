"""
database.py — Supabase interaction layer for Ramen.

Handles all CRUD operations across the 4 tables.
Embeddings (text-embedding-3-small) are generated and stored for every
entity type and element to enable high-performance scoped semantic search.
"""

import os
import json
from typing import Optional

import openai
from supabase import create_client, Client


# ── Clients ────────────────────────────────────────────────────────────────────

def get_client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_KEY"]
    return create_client(url, key)


def _openai_client() -> openai.OpenAI:
    return openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ── Embedding generation ───────────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    """Generate a 1536-dim embedding using text-embedding-3-small."""
    client = _openai_client()
    # Truncate to avoid token limits
    text = text[:4000]
    res = client.embeddings.create(model="text-embedding-3-small", input=text)
    return res.data[0].embedding


def _entity_embed_text(name: str, description: str) -> str:
    return f"{name}: {description}"


def _element_embed_text(name: str, fields: dict) -> str:
    field_summary = " ".join(
        f"{k}={v.get('value', v) if isinstance(v, dict) else v}"
        for k, v in list(fields.items())[:10]
    )
    return f"{name} {field_summary}"


# ── Ontology Entities ──────────────────────────────────────────────────────────

def list_entity_types() -> list[dict]:
    client = get_client()
    res = client.table("ontology_entities").select("id,name,description,created_at").execute()
    return res.data or []


def create_entity_type(name: str, description: str) -> dict:
    client = get_client()
    embedding = embed(_entity_embed_text(name, description))
    res = (
        client.table("ontology_entities")
        .insert({"name": name, "description": description, "embedding": embedding})
        .execute()
    )
    return res.data[0] if res.data else {}


def get_entity_type(entity_id: int) -> Optional[dict]:
    client = get_client()
    res = (
        client.table("ontology_entities")
        .select("id,name,description,created_at")
        .eq("id", entity_id)
        .execute()
    )
    return res.data[0] if res.data else None


def update_entity_embedding(entity_id: int) -> None:
    """Regenerate and store the embedding for an existing entity type."""
    entity = get_entity_type(entity_id)
    if not entity:
        return
    embedding = embed(_entity_embed_text(entity["name"], entity.get("description", "")))
    client = get_client()
    client.table("ontology_entities").update({"embedding": embedding}).eq("id", entity_id).execute()


def semantic_search_entity_types(
    query_embedding: list[float],
    threshold: float = 0.70,
    count: int = 5,
) -> list[dict]:
    """
    Cosine similarity search over ontology_entities.
    Returns records with a 'similarity' field (0.0–1.0).
    Falls back to empty list if pgvector RPC is not yet available.
    """
    client = get_client()
    try:
        res = client.rpc(
            "match_entity_types",
            {
                "query_embedding": query_embedding,
                "match_threshold": threshold,
                "match_count": count,
            },
        ).execute()
        return res.data or []
    except Exception:
        return []


# ── Ontology Relationships ─────────────────────────────────────────────────────

def list_relationship_types() -> list[dict]:
    client = get_client()
    res = client.table("ontology_relationships").select("*").execute()
    return res.data or []


def create_relationship_type(
    name: str,
    description: str,
    from_entity_type_id: int,
    to_entity_type_id: int,
) -> dict:
    client = get_client()
    res = (
        client.table("ontology_relationships")
        .insert(
            {
                "name": name,
                "description": description,
                "from_entity_type_id": from_entity_type_id,
                "to_entity_type_id": to_entity_type_id,
            }
        )
        .execute()
    )
    return res.data[0] if res.data else {}


def ensure_same_as_relationship_type() -> Optional[dict]:
    """Ensure the SAME_AS relationship type exists (self-referential)."""
    rel_types = list_relationship_types()
    for r in rel_types:
        if r["name"].upper() == "SAME_AS":
            return r
    # Can't create without entity type IDs — caller handles this
    return None


# ── Elements ───────────────────────────────────────────────────────────────────

def list_elements(entity_type_id: Optional[int] = None) -> list[dict]:
    client = get_client()
    query = client.table("elements").select("id,name,entity_type_id,fields,created_at")
    if entity_type_id is not None:
        query = query.eq("entity_type_id", entity_type_id)
    res = query.execute()
    return res.data or []


def create_element(name: str, entity_type_id: int, fields: dict) -> dict:
    """
    Create a new element with embedding.

    `fields` structure:
        { "field_name": { "value": <any>, "description": "<mandatory business description>" }, ... }
    """
    client = get_client()
    embedding = embed(_element_embed_text(name, fields))
    res = (
        client.table("elements")
        .insert(
            {
                "name": name,
                "entity_type_id": entity_type_id,
                "fields": fields,
                "embedding": embedding,
            }
        )
        .execute()
    )
    return res.data[0] if res.data else {}


def update_element_fields(element_id: int, new_metadata: dict) -> dict:
    """
    Deep-merge new_metadata into the existing fields JSONB column.

    Rules:
    - New keys are added.
    - Existing keys are NOT overwritten (their values are preserved).
    - If an existing key is missing a 'description', it is enriched from new_metadata.
    - Embedding is regenerated after the merge.
    """
    existing = get_element(element_id)
    if not existing:
        return {}

    current_fields: dict = existing.get("fields") or {}
    merged = dict(current_fields)

    for key, new_val in new_metadata.items():
        if key not in merged:
            # Brand-new field: add it
            merged[key] = new_val
        else:
            existing_val = merged[key]
            if isinstance(existing_val, dict) and isinstance(new_val, dict):
                # Enrich: only add sub-keys that don't exist yet
                for sub_k, sub_v in new_val.items():
                    if sub_k not in existing_val or not existing_val.get(sub_k):
                        existing_val[sub_k] = sub_v
                merged[key] = existing_val
            # If existing value is not a dict, keep it (never overwrite)

    # Regenerate embedding with enriched data
    embedding = embed(_element_embed_text(existing["name"], merged))

    client = get_client()
    res = (
        client.table("elements")
        .update({"fields": merged, "embedding": embedding})
        .eq("id", element_id)
        .execute()
    )
    return res.data[0] if res.data else {}


def get_element(element_id: int) -> Optional[dict]:
    client = get_client()
    res = (
        client.table("elements")
        .select("id,name,entity_type_id,fields,created_at")
        .eq("id", element_id)
        .execute()
    )
    return res.data[0] if res.data else None


def semantic_search_elements_in_entity(
    query_embedding: list[float],
    entity_type_id: int,
    threshold: float = 0.70,
    count: int = 5,
) -> list[dict]:
    """
    Scoped cosine similarity search — only within a specific entity type.
    Uses the match_elements_within_entity Postgres RPC.
    Falls back to empty list if RPC is not available.
    """
    client = get_client()
    try:
        res = client.rpc(
            "match_elements_within_entity",
            {
                "query_embedding": query_embedding,
                "target_ontology_id": entity_type_id,
                "match_threshold": threshold,
                "match_count": count,
            },
        ).execute()
        return res.data or []
    except Exception:
        return []


# ── Element Relationships ──────────────────────────────────────────────────────

def list_element_relationships() -> list[dict]:
    client = get_client()
    res = client.table("element_relationships").select("*").execute()
    return res.data or []


def create_element_relationship(
    from_element_id: int,
    to_element_id: int,
    relationship_type_id: int,
    description: str,
) -> dict:
    """
    description: mandatory business description of this specific relationship instance.
    """
    client = get_client()
    res = (
        client.table("element_relationships")
        .insert(
            {
                "from_element_id": from_element_id,
                "to_element_id": to_element_id,
                "relationship_type_id": relationship_type_id,
                "description": description,
            }
        )
        .execute()
    )
    return res.data[0] if res.data else {}


# ── Graph helpers ──────────────────────────────────────────────────────────────

def get_full_graph() -> dict:
    """Return all graph data (used for visualization, not for LLM context)."""
    return {
        "ontology_entities": list_entity_types(),
        "ontology_relationships": list_relationship_types(),
        "elements": list_elements(),
        "element_relationships": list_element_relationships(),
    }


def get_active_slice(entity_type_id: int, similar_elements: list[dict]) -> dict:
    """
    Return a lightweight context slice for the LLM:
    the matched entity type + the most similar elements found by semantic search.
    """
    entity = get_entity_type(entity_type_id)
    return {
        "matched_entity_type": entity,
        "similar_elements": similar_elements,
    }
