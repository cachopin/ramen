"""
database.py — Supabase interaction layer for Ramen.

Handles all CRUD operations across the 4 tables.
Embeddings (text-embedding-3-small) are generated and stored for every
entity type and element to enable high-performance scoped semantic search.

Highlander merge: merge_elements_by_name() finds all elements matching a name,
picks the oldest as Survivor, deep-merges all fields, retargets relationships,
and deletes the duplicates. There can be only one.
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
    """Cosine similarity search over ontology_entities. Falls back to [] on error."""
    client = get_client()
    try:
        res = client.rpc(
            "match_entity_types",
            {"query_embedding": query_embedding, "match_threshold": threshold, "match_count": count},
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


def get_or_create_same_as_rel_type(entity_type_id: int) -> Optional[int]:
    """
    Ensure a self-referential SAME_AS relationship type exists for the given entity type.
    Returns its id, or None on failure.
    """
    rel_types = list_relationship_types()
    for r in rel_types:
        if r["name"].upper() == "SAME_AS" and r.get("from_entity_type_id") == entity_type_id:
            return r["id"]
    try:
        rel = create_relationship_type(
            "SAME_AS",
            "Marks two elements as referring to the same real-world entity, flagging them for future deduplication.",
            entity_type_id,
            entity_type_id,
        )
        return rel.get("id")
    except Exception:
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
    `fields` structure:
        { "field_name": { "value": <any>, "description": "<business description>" }, ... }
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
    - New keys are added.
    - Existing keys are NEVER overwritten.
    - Missing descriptions are enriched from new_metadata.
    - Embedding is regenerated after the merge.
    """
    existing = get_element(element_id)
    if not existing:
        return {}

    current_fields: dict = existing.get("fields") or {}
    merged = dict(current_fields)

    for key, new_val in new_metadata.items():
        if key not in merged:
            merged[key] = new_val
        else:
            existing_val = merged[key]
            if isinstance(existing_val, dict) and isinstance(new_val, dict):
                for sub_k, sub_v in new_val.items():
                    if sub_k not in existing_val or not existing_val.get(sub_k):
                        existing_val[sub_k] = sub_v
                merged[key] = existing_val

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


def find_elements_by_name(name: str, threshold: float = 0.78) -> list[dict]:
    """
    Find elements matching a name using two strategies:
    1. ILIKE substring match (fast, exact-ish)
    2. Embedding similarity fallback across all elements

    Returns all candidates regardless of entity type.
    """
    client = get_client()

    # Strategy 1: substring match
    res = (
        client.table("elements")
        .select("id,name,entity_type_id,fields,created_at")
        .ilike("name", f"%{name}%")
        .execute()
    )
    results = res.data or []

    # Strategy 2: embedding fallback if ILIKE found nothing
    if not results:
        query_embedding = embed(name)
        try:
            res2 = client.rpc(
                "match_elements_global",
                {"query_embedding": query_embedding, "match_threshold": threshold, "match_count": 10},
            ).execute()
            results = res2.data or []
        except Exception:
            pass

    return results


def semantic_search_elements_in_entity(
    query_embedding: list[float],
    entity_type_id: int,
    threshold: float = 0.70,
    count: int = 5,
) -> list[dict]:
    """Scoped cosine similarity search within a specific entity type."""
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


# ── Highlander Merge ───────────────────────────────────────────────────────────

def _deep_merge_fields(base: dict, incoming: dict) -> dict:
    """
    Non-destructive deep merge.
    - New keys from incoming are added to base.
    - Existing keys in base are kept; only missing sub-keys are filled.
    """
    merged = dict(base)
    for key, val in incoming.items():
        if key not in merged:
            merged[key] = val
        elif isinstance(merged[key], dict) and isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if sub_k not in merged[key] or not merged[key].get(sub_k):
                    merged[key][sub_k] = sub_v
    return merged


def merge_elements_by_name(name: str, similarity_threshold: float = 0.78) -> dict:
    """
    Highlander Pattern — there can be only one.

    1. Find ALL elements whose name matches `name` (ILIKE + embedding fallback).
    2. Pick the oldest (lowest created_at) as the Survivor.
    3. Deep-merge all duplicate fields into the Survivor (non-destructive).
    4. Retarget all element_relationships from duplicates → Survivor.
    5. Delete duplicates.
    6. Regenerate Survivor's embedding with enriched data.

    Returns a summary dict with merged/survivor/deleted info.
    """
    candidates = find_elements_by_name(name, threshold=similarity_threshold)

    if not candidates:
        return {
            "merged": False,
            "reason": f"No elements found matching \"{name}\".",
            "candidates": [],
        }

    if len(candidates) == 1:
        return {
            "merged": False,
            "reason": f"Only one element found matching \"{name}\" — nothing to merge.",
            "candidates": candidates,
            "survivor": candidates[0],
        }

    # Sort by created_at ascending → oldest first = Survivor
    candidates_sorted = sorted(candidates, key=lambda x: x.get("created_at") or "")
    survivor = candidates_sorted[0]
    duplicates = candidates_sorted[1:]

    # Merge all fields into the survivor's field set
    merged_fields = dict(survivor.get("fields") or {})
    for dup in duplicates:
        dup_fields = dup.get("fields") or {}
        merged_fields = _deep_merge_fields(merged_fields, dup_fields)

    new_embedding = embed(_element_embed_text(survivor["name"], merged_fields))

    client = get_client()
    dup_ids = [d["id"] for d in duplicates]

    # Retarget relationships: from_element_id
    for dup_id in dup_ids:
        try:
            client.table("element_relationships").update(
                {"from_element_id": survivor["id"]}
            ).eq("from_element_id", dup_id).execute()
        except Exception:
            pass

    # Retarget relationships: to_element_id
    for dup_id in dup_ids:
        try:
            client.table("element_relationships").update(
                {"to_element_id": survivor["id"]}
            ).eq("to_element_id", dup_id).execute()
        except Exception:
            pass

    # Update survivor with merged fields + fresh embedding
    client.table("elements").update(
        {"fields": merged_fields, "embedding": new_embedding}
    ).eq("id", survivor["id"]).execute()

    # Delete duplicates
    for dup_id in dup_ids:
        client.table("elements").delete().eq("id", dup_id).execute()

    return {
        "merged": True,
        "survivor": {**survivor, "fields": merged_fields},
        "merged_count": len(duplicates),
        "deleted_names": [d["name"] for d in duplicates],
        "deleted_ids": dup_ids,
        "total_fields_after_merge": len(merged_fields),
    }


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
    return {
        "ontology_entities": list_entity_types(),
        "ontology_relationships": list_relationship_types(),
        "elements": list_elements(),
        "element_relationships": list_element_relationships(),
    }


def get_active_slice(entity_type_id: int, similar_elements: list[dict]) -> dict:
    entity = get_entity_type(entity_type_id)
    return {
        "matched_entity_type": entity,
        "similar_elements": similar_elements,
    }
