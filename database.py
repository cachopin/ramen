import os
from supabase import create_client, Client
from typing import Optional

def get_client() -> Client:
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_KEY"]
    return create_client(url, key)


# ── Ontology Entities ─────────────────────────────────────────────────────────

def list_entity_types() -> list[dict]:
    client = get_client()
    res = client.table("ontology_entities").select("*").execute()
    return res.data or []


def create_entity_type(name: str, description: str) -> dict:
    client = get_client()
    res = (
        client.table("ontology_entities")
        .insert({"name": name, "description": description})
        .execute()
    )
    return res.data[0] if res.data else {}


def get_entity_type(entity_id: int) -> Optional[dict]:
    client = get_client()
    res = (
        client.table("ontology_entities")
        .select("*")
        .eq("id", entity_id)
        .execute()
    )
    return res.data[0] if res.data else None


# ── Ontology Relationships ────────────────────────────────────────────────────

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


# ── Elements ──────────────────────────────────────────────────────────────────

def list_elements(entity_type_id: Optional[int] = None) -> list[dict]:
    client = get_client()
    query = client.table("elements").select("*")
    if entity_type_id is not None:
        query = query.eq("entity_type_id", entity_type_id)
    res = query.execute()
    return res.data or []


def create_element(
    name: str,
    entity_type_id: int,
    fields: dict,
) -> dict:
    """
    `fields` is a dict where each value is itself a dict with keys:
        - "value": the field value
        - "description": a mandatory business description of the field
    Example:
        {
          "issued_date": {"value": "2024-01-15", "description": "Date the document was issued"},
          "grantor":     {"value": "Paco",       "description": "Person granting the power"}
        }
    """
    client = get_client()
    res = (
        client.table("elements")
        .insert(
            {
                "name": name,
                "entity_type_id": entity_type_id,
                "fields": fields,
            }
        )
        .execute()
    )
    return res.data[0] if res.data else {}


def update_element_fields(element_id: int, fields: dict) -> dict:
    client = get_client()
    res = (
        client.table("elements")
        .update({"fields": fields})
        .eq("id", element_id)
        .execute()
    )
    return res.data[0] if res.data else {}


def get_element(element_id: int) -> Optional[dict]:
    client = get_client()
    res = (
        client.table("elements")
        .select("*")
        .eq("id", element_id)
        .execute()
    )
    return res.data[0] if res.data else None


# ── Element Relationships ─────────────────────────────────────────────────────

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
    `description` is a mandatory business description of this specific
    instance of the relationship (not just the type).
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


def get_full_graph() -> dict:
    """Return all entities, relationships, elements, and element_relationships."""
    return {
        "ontology_entities": list_entity_types(),
        "ontology_relationships": list_relationship_types(),
        "elements": list_elements(),
        "element_relationships": list_element_relationships(),
    }
