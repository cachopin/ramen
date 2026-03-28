# Copyright (C) 2026 Alejandro Fernandez Rodriguez
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
database.py — Supabase interaction layer for Ramen.

All data operations are scoped to an instance_id — a UUID that represents one
isolated knowledge graph. No data crosses instance boundaries.

Operations:
  - Instance CRUD: list_instances / create_instance / get_instance
  - CRUD for ontology_entities, ontology_relationships, elements, element_relationships
  - Embedding generation (text-embedding-3-small) stored on every write
  - Semantic search (pgvector RPC, with fallback)
  - Highlander merge: merge_elements_by_name()
  - Deletion: delete_element(), delete_relationship()
  - Inversion: invert_relationship()
  - Implicit name-based resolution — callers never need raw IDs
"""

import os
import json
import uuid as _uuid_mod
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


# ── Instances ──────────────────────────────────────────────────────────────────

def list_instances() -> list[dict]:
    client = get_client()
    res = client.table("instances").select("id,name,code,created_at").order("created_at").execute()
    return res.data or []


def create_instance(name: str) -> dict:
    """Create a new instance with an auto-generated short code."""
    client = get_client()
    new_id = str(_uuid_mod.uuid4())
    code = new_id[:8]  # first 8 hex chars, guaranteed unique via UUID
    res = (
        client.table("instances")
        .insert({"id": new_id, "name": name, "code": code})
        .execute()
    )
    return res.data[0] if res.data else {}


def get_instance(instance_id: str) -> Optional[dict]:
    client = get_client()
    res = (
        client.table("instances")
        .select("id,name,code,created_at")
        .eq("id", instance_id)
        .execute()
    )
    return res.data[0] if res.data else None


def update_instance_name(instance_id: str, new_name: str) -> bool:
    client = get_client()
    try:
        client.table("instances").update({"name": new_name}).eq("id", instance_id).execute()
        return True
    except Exception as e:
        print(f"[DB] update_instance_name error: {e}", flush=True)
        return False


def delete_instance(instance_id: str) -> bool:
    """Delete an instance and ALL its data (cascades via FK)."""
    client = get_client()
    try:
        client.table("instances").delete().eq("id", instance_id).execute()
        return True
    except Exception as e:
        print(f"[DB] delete_instance error: {e}", flush=True)
        return False


def wipe_instance_data(instance_id: str) -> dict:
    """
    Erase all content in the instance (elements, relationships, entity types,
    relationship types) while keeping the instance record itself intact.
    Returns counts of deleted rows per table.
    """
    client = get_client()
    counts: dict[str, int] = {}
    # Order matters: child tables first to satisfy FK constraints
    tables = [
        "element_relationships",   # refs elements
        "elements",                # refs ontology_entities
        "ontology_relationships",  # refs ontology_entities
        "ontology_entities",       # root ontology
    ]
    for table in tables:
        try:
            res = (
                client.table(table)
                .delete()
                .eq("instance_id", instance_id)
                .execute()
            )
            counts[table] = len(res.data or [])
        except Exception as e:
            print(f"[DB] wipe_instance_data error on {table}: {e}", flush=True)
            counts[table] = -1
    return counts


# ── Ontology Entities ──────────────────────────────────────────────────────────

def list_entity_types(instance_id: str) -> list[dict]:
    client = get_client()
    res = (
        client.table("ontology_entities")
        .select("id,name,description,created_at")
        .eq("instance_id", instance_id)
        .execute()
    )
    return res.data or []


def create_entity_type(name: str, description: str, instance_id: str) -> dict:
    client = get_client()
    embedding = embed(_entity_embed_text(name, description))
    res = (
        client.table("ontology_entities")
        .insert({
            "name": name,
            "description": description,
            "embedding": embedding,
            "instance_id": instance_id,
        })
        .execute()
    )
    return res.data[0] if res.data else {}


def update_entity_type_description(entity_type_id: int, new_description: str) -> bool:
    """Overwrite the description of an existing entity type and refresh its embedding."""
    client = get_client()
    try:
        row = client.table("ontology_entities").select("name").eq("id", entity_type_id).execute()
        name = (row.data or [{}])[0].get("name", "")
        new_embedding = embed(_entity_embed_text(name, new_description))
        client.table("ontology_entities").update(
            {"description": new_description, "embedding": new_embedding}
        ).eq("id", entity_type_id).execute()
        return True
    except Exception as e:
        print(f"[DB] update_entity_type_description error: {e}", flush=True)
        return False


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
    instance_id: str,
    threshold: float = 0.70,
    count: int = 5,
) -> list[dict]:
    client = get_client()
    try:
        res = client.rpc(
            "match_entity_types",
            {
                "query_embedding": query_embedding,
                "match_threshold": threshold,
                "match_count": count,
                "p_instance_id": instance_id,
            },
        ).execute()
        return res.data or []
    except Exception:
        return []


# ── Ontology Relationships ─────────────────────────────────────────────────────

def list_relationship_types(instance_id: str) -> list[dict]:
    client = get_client()
    res = (
        client.table("ontology_relationships")
        .select("*")
        .eq("instance_id", instance_id)
        .execute()
    )
    return res.data or []


def create_relationship_type(
    name: str,
    description: str,
    from_entity_type_id: int,
    to_entity_type_id: int,
    instance_id: str,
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
                "instance_id": instance_id,
            }
        )
        .execute()
    )
    return res.data[0] if res.data else {}


def get_or_create_same_as_rel_type(entity_type_id: int, instance_id: str) -> Optional[int]:
    rel_types = list_relationship_types(instance_id)
    for r in rel_types:
        if r["name"].upper() == "SAME_AS" and r.get("from_entity_type_id") == entity_type_id:
            return r["id"]
    try:
        rel = create_relationship_type(
            "SAME_AS",
            "Marks two elements as referring to the same real-world entity.",
            entity_type_id,
            entity_type_id,
            instance_id,
        )
        return rel.get("id")
    except Exception:
        return None


# ── Elements ───────────────────────────────────────────────────────────────────

def list_elements(instance_id: str, entity_type_id: Optional[int] = None) -> list[dict]:
    client = get_client()
    query = (
        client.table("elements")
        .select("id,name,entity_type_id,fields,created_at")
        .eq("instance_id", instance_id)
    )
    if entity_type_id is not None:
        query = query.eq("entity_type_id", entity_type_id)
    res = query.execute()
    return res.data or []


def create_element(name: str, entity_type_id: int, fields: dict, instance_id: str) -> dict:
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
                "instance_id": instance_id,
            }
        )
        .execute()
    )
    return res.data[0] if res.data else {}


def force_set_element_fields(element_id: int, fields_override: dict) -> dict:
    """
    Force-overwrite specific fields on an element (used by bulk update_set).
    fields_override: dict of { field_name: { value, type, description? } }
    Existing fields NOT in fields_override are preserved unchanged.
    """
    existing = get_element(element_id)
    if not existing:
        return {}
    current_fields: dict = dict(existing.get("fields") or {})
    for key, new_val in fields_override.items():
        current_fields[key] = new_val
    embedding = embed(_element_embed_text(existing["name"], current_fields))
    client = get_client()
    res = (
        client.table("elements")
        .update({"fields": current_fields, "embedding": embedding})
        .eq("id", element_id)
        .execute()
    )
    return res.data[0] if res.data else {}


def update_element_fields(element_id: int, new_metadata: dict) -> dict:
    """Deep-merge: new keys added, existing keys never overwritten."""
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


def add_alias_to_element(element_id: int, alias: str) -> bool:
    """
    Append `alias` to the element's `also_known_as` field (comma-separated list).
    Creates the field if it doesn't exist; extends it if it does.
    Returns True on success, False on failure.
    """
    try:
        existing = get_element(element_id)
        if not existing:
            return False
        current_fields: dict = dict(existing.get("fields") or {})
        aka = current_fields.get("also_known_as")
        if aka and isinstance(aka, dict):
            cur_val = aka.get("value", "")
            aliases = [a.strip() for a in cur_val.split(",") if a.strip()]
            if alias not in aliases:
                aliases.append(alias)
            new_val = ", ".join(aliases)
        else:
            new_val = alias
        current_fields["also_known_as"] = {
            "value": new_val,
            "type": "text",
            "description": "Alternative name(s) or alias(es) for this entity.",
        }
        new_embedding = embed(_element_embed_text(existing["name"], current_fields))
        get_client().table("elements").update(
            {"fields": current_fields, "embedding": new_embedding}
        ).eq("id", element_id).execute()
        return True
    except Exception:
        return False


def get_element(element_id: int) -> Optional[dict]:
    client = get_client()
    res = (
        client.table("elements")
        .select("id,name,entity_type_id,fields,created_at")
        .eq("id", element_id)
        .execute()
    )
    return res.data[0] if res.data else None


def delete_element(element_id: int) -> dict:
    """
    Delete an element and all its relationships (both directions).
    Returns { deleted: bool, id: int }
    """
    client = get_client()
    try:
        client.table("element_relationships").delete().eq("from_element_id", element_id).execute()
        client.table("element_relationships").delete().eq("to_element_id", element_id).execute()
    except Exception:
        pass
    client.table("elements").delete().eq("id", element_id).execute()
    return {"deleted": True, "id": element_id}


def find_element_by_exact_name(
    name: str,
    entity_type_id: int,
    instance_id: str,
) -> Optional[dict]:
    """
    Case-insensitive exact name match within an entity type.
    Returns the element dict or None. Used by reconcile before semantic search
    to avoid the embedding-drift false-negative that causes duplicates.
    """
    client = get_client()
    res = (
        client.table("elements")
        .select("id, name, entity_type_id, fields")
        .eq("instance_id", instance_id)
        .eq("entity_type_id", entity_type_id)
        .ilike("name", name.strip())
        .limit(1)
        .execute()
    )
    if res.data:
        row = res.data[0]
        if isinstance(row.get("fields"), str):
            import json as _json
            row["fields"] = _json.loads(row["fields"])
        return row
    return None


def find_elements_with_field_keys(
    field_keys: list[str],
    instance_id: str,
    exclude_entity_type_id: Optional[int] = None,
) -> list[dict]:
    """
    Return all elements (in the instance) that have ALL of the given field keys.
    Used for migration detection when a new entity type is registered.
    """
    if not field_keys:
        return []
    client = get_client()
    res = (
        client.table("elements")
        .select("id, name, entity_type_id, fields")
        .eq("instance_id", instance_id)
        .execute()
    )
    results = []
    for row in res.data or []:
        if exclude_entity_type_id and row.get("entity_type_id") == exclude_entity_type_id:
            continue
        fields = row.get("fields") or {}
        if isinstance(fields, str):
            import json as _json
            try:
                fields = _json.loads(fields)
            except Exception:
                fields = {}
        if all(k in fields for k in field_keys):
            row["fields"] = fields
            results.append(row)
    return results


def find_elements_by_name(
    name: str,
    instance_id: str,
    threshold: float = 0.78,
) -> list[dict]:
    """
    Find elements by name within an instance: ILIKE first, embedding fallback.
    Returns all matches regardless of entity type.
    """
    client = get_client()
    res = (
        client.table("elements")
        .select("id,name,entity_type_id,fields,created_at")
        .eq("instance_id", instance_id)
        .ilike("name", f"%{name}%")
        .execute()
    )
    results = res.data or []

    if not results:
        query_embedding = embed(name)
        try:
            res2 = client.rpc(
                "match_elements_global",
                {
                    "query_embedding": query_embedding,
                    "match_threshold": threshold,
                    "match_count": 10,
                    "p_instance_id": instance_id,
                },
            ).execute()
            results = res2.data or []
        except Exception:
            pass

    return results


def semantic_search_elements_in_entity(
    query_embedding: list[float],
    entity_type_id: int,
    instance_id: str,
    threshold: float = 0.70,
    count: int = 5,
) -> list[dict]:
    client = get_client()
    try:
        res = client.rpc(
            "match_elements_within_entity",
            {
                "query_embedding": query_embedding,
                "target_ontology_id": entity_type_id,
                "match_threshold": threshold,
                "match_count": count,
                "p_instance_id": instance_id,
            },
        ).execute()
        return res.data or []
    except Exception:
        return []


# ── Highlander Merge ───────────────────────────────────────────────────────────

def _deep_merge_fields(base: dict, incoming: dict) -> dict:
    merged = dict(base)
    for key, val in incoming.items():
        if key not in merged:
            merged[key] = val
        elif isinstance(merged[key], dict) and isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if sub_k not in merged[key] or not merged[key].get(sub_k):
                    merged[key][sub_k] = sub_v
    return merged


def merge_elements_by_name(
    name: str,
    instance_id: str,
    similarity_threshold: float = 0.78,
) -> dict:
    """
    Highlander Pattern — there can be only one.
    Finds all elements matching `name` within the instance, picks oldest as Survivor,
    deep-merges all fields, retargets relationships, deletes duplicates.
    """
    candidates = find_elements_by_name(name, instance_id, threshold=similarity_threshold)

    if not candidates:
        return {"merged": False, "reason": f'No elements found matching "{name}".', "candidates": []}

    if len(candidates) == 1:
        return {
            "merged": False,
            "reason": f'Only one element found matching "{name}" — nothing to merge.',
            "candidates": candidates,
            "survivor": candidates[0],
        }

    candidates_sorted = sorted(candidates, key=lambda x: x.get("created_at") or "")
    survivor = candidates_sorted[0]
    duplicates = candidates_sorted[1:]

    merged_fields = dict(survivor.get("fields") or {})
    for dup in duplicates:
        merged_fields = _deep_merge_fields(merged_fields, dup.get("fields") or {})

    new_embedding = embed(_element_embed_text(survivor["name"], merged_fields))
    client = get_client()
    dup_ids = [d["id"] for d in duplicates]

    for dup_id in dup_ids:
        try:
            client.table("element_relationships").update({"from_element_id": survivor["id"]}).eq("from_element_id", dup_id).execute()
            client.table("element_relationships").update({"to_element_id": survivor["id"]}).eq("to_element_id", dup_id).execute()
        except Exception:
            pass

    client.table("elements").update({"fields": merged_fields, "embedding": new_embedding}).eq("id", survivor["id"]).execute()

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


def merge_elements_by_ids(id_survivor: int, id_to_delete: int) -> dict:
    """
    Explicitly merge two specific elements by ID.
    Survivor keeps its name; duplicate's fields are deep-merged in; relationships retargeted.
    """
    survivor = get_element(id_survivor)
    to_delete = get_element(id_to_delete)
    if not survivor or not to_delete:
        return {"merged": False, "reason": "One or both elements not found."}

    merged_fields = _deep_merge_fields(survivor.get("fields") or {}, to_delete.get("fields") or {})
    new_embedding = embed(_element_embed_text(survivor["name"], merged_fields))

    client = get_client()
    try:
        client.table("element_relationships").update({"from_element_id": id_survivor}).eq("from_element_id", id_to_delete).execute()
        client.table("element_relationships").update({"to_element_id": id_survivor}).eq("to_element_id", id_to_delete).execute()
    except Exception:
        pass

    client.table("elements").update({"fields": merged_fields, "embedding": new_embedding}).eq("id", id_survivor).execute()
    client.table("elements").delete().eq("id", id_to_delete).execute()

    return {
        "merged": True,
        "survivor": {**survivor, "fields": merged_fields},
        "deleted_name": to_delete["name"],
        "deleted_id": id_to_delete,
        "total_fields_after_merge": len(merged_fields),
    }


def find_duplicates_in_entity_type(
    entity_type_id: int,
    instance_id: str,
    threshold: float = 0.82,
) -> list[dict]:
    """
    Scan all elements of an entity type (within instance) for likely duplicates.
    Phase 1: Exact name match (case-insensitive).
    Phase 2: Embedding similarity scan for near-matches above threshold.
    Returns a list of duplicate pairs: [{"a": el, "b": el, "similarity": float}]
    """
    from collections import defaultdict

    elements = list_elements(instance_id, entity_type_id)
    if len(elements) < 2:
        return []

    visited_pairs: set = set()
    groups: list[dict] = []

    # Phase 1: Exact name duplicates
    name_groups: dict = defaultdict(list)
    for el in elements:
        key = el["name"].strip().lower()
        name_groups[key].append(el)

    for name_key, group in name_groups.items():
        for i, el_a in enumerate(group):
            for el_b in group[i + 1:]:
                pair = tuple(sorted([el_a["id"], el_b["id"]]))
                if pair not in visited_pairs:
                    visited_pairs.add(pair)
                    groups.append({"a": el_a, "b": el_b, "similarity": 1.0})

    # Phase 2: Embedding similarity
    for el in elements:
        embedding = embed(el["name"])
        matches = semantic_search_elements_in_entity(
            embedding, entity_type_id, instance_id, threshold=threshold, count=10
        )
        matches = [m for m in matches if m.get("id") != el["id"] and m.get("similarity", 0) >= threshold]
        for match in matches:
            pair = tuple(sorted([el["id"], match["id"]]))
            if pair in visited_pairs:
                continue
            visited_pairs.add(pair)
            groups.append({
                "a": el,
                "b": match,
                "similarity": match.get("similarity", 0.0),
            })

    groups.sort(key=lambda g: g["similarity"], reverse=True)
    return groups


# ── Element Relationships ──────────────────────────────────────────────────────

def list_element_relationships(instance_id: str) -> list[dict]:
    client = get_client()
    res = (
        client.table("element_relationships")
        .select("*")
        .eq("instance_id", instance_id)
        .execute()
    )
    return res.data or []


def create_element_relationship(
    from_element_id: int,
    to_element_id: int,
    relationship_type_id: int,
    description: str,
    instance_id: str,
) -> dict:
    client = get_client()
    # Idempotency check: skip if this exact edge already exists
    try:
        existing = (
            client.table("element_relationships")
            .select("id")
            .eq("from_element_id", from_element_id)
            .eq("to_element_id", to_element_id)
            .eq("relationship_type_id", relationship_type_id)
            .execute()
        )
        if existing.data:
            return existing.data[0]
    except Exception:
        pass

    res = (
        client.table("element_relationships")
        .insert(
            {
                "from_element_id": from_element_id,
                "to_element_id": to_element_id,
                "relationship_type_id": relationship_type_id,
                "description": description,
                "instance_id": instance_id,
            }
        )
        .execute()
    )
    return res.data[0] if res.data else {}


def find_relationships_between(
    element_a_id: int,
    element_b_id: int,
    rel_type_id: Optional[int] = None,
) -> list[dict]:
    """Return all relationships between two elements in either direction."""
    client = get_client()
    results = []
    for from_id, to_id in [(element_a_id, element_b_id), (element_b_id, element_a_id)]:
        q = (
            client.table("element_relationships")
            .select("*")
            .eq("from_element_id", from_id)
            .eq("to_element_id", to_id)
        )
        if rel_type_id:
            q = q.eq("relationship_type_id", rel_type_id)
        res = q.execute()
        results.extend(res.data or [])
    return results


def delete_relationship(
    from_element_id: int,
    to_element_id: int,
    rel_type_id: Optional[int] = None,
) -> dict:
    """
    Delete element relationships from from_element → to_element.
    If rel_type_id provided, only that relationship type is deleted.
    Returns { deleted: bool, count: int }.
    """
    client = get_client()
    q = (
        client.table("element_relationships")
        .select("id")
        .eq("from_element_id", from_element_id)
        .eq("to_element_id", to_element_id)
    )
    if rel_type_id:
        q = q.eq("relationship_type_id", rel_type_id)
    res = q.execute()
    rows = res.data or []

    if not rows:
        return {"deleted": False, "count": 0, "reason": "No matching relationship found."}

    for row in rows:
        client.table("element_relationships").delete().eq("id", row["id"]).execute()

    return {"deleted": True, "count": len(rows)}


def invert_relationship(
    from_element_id: int,
    to_element_id: int,
    rel_type_id: Optional[int] = None,
    instance_id: str = "",
) -> dict:
    """
    Find the relationship A→B, delete it, recreate it as B→A.
    Returns { inverted: bool, old_rel, new_rel }.
    """
    client = get_client()
    q = (
        client.table("element_relationships")
        .select("*")
        .eq("from_element_id", from_element_id)
        .eq("to_element_id", to_element_id)
    )
    if rel_type_id:
        q = q.eq("relationship_type_id", rel_type_id)
    res = q.execute()
    existing = res.data or []

    if not existing:
        q2 = (
            client.table("element_relationships")
            .select("*")
            .eq("from_element_id", to_element_id)
            .eq("to_element_id", from_element_id)
        )
        if rel_type_id:
            q2 = q2.eq("relationship_type_id", rel_type_id)
        res2 = q2.execute()
        if res2.data:
            return {
                "inverted": False,
                "reason": "Relationship already goes in the requested direction.",
                "existing": res2.data[0],
            }
        return {"inverted": False, "reason": "No relationship found between these elements.", "existing": None}

    old_rel = existing[0]
    original_desc = old_rel.get("description", "")
    used_rel_type_id = old_rel["relationship_type_id"]
    rel_instance_id = old_rel.get("instance_id", instance_id)

    client.table("element_relationships").delete().eq("id", old_rel["id"]).execute()

    new_rel = create_element_relationship(
        to_element_id,
        from_element_id,
        used_rel_type_id,
        f"[Inverted] {original_desc}".strip(),
        rel_instance_id,
    )

    return {"inverted": True, "old_rel": old_rel, "new_rel": new_rel}


# ── Graph helpers ──────────────────────────────────────────────────────────────

def get_full_graph(instance_id: str) -> dict:
    return {
        "ontology_entities": list_entity_types(instance_id),
        "ontology_relationships": list_relationship_types(instance_id),
        "elements": list_elements(instance_id),
        "element_relationships": list_element_relationships(instance_id),
    }


def get_active_slice(entity_type_id: int, similar_elements: list[dict]) -> dict:
    entity = get_entity_type(entity_type_id)
    return {"matched_entity_type": entity, "similar_elements": similar_elements}
