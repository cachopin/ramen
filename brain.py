"""
brain.py — LlamaIndex + GPT-4o reasoning engine for Ramen.

Two-Step Reconciliation Funnel:
  Step A (Ontology Check): Embedding search on entity types.
    >0.90 → use existing   |   0.70–0.90 → ask user   |   <0.70 → create new
  Step B (Scoped Element Search): Embedding search within the locked entity type.
    >0.85 → UPDATE MODE    |   <0.85 → INSERT

Context Optimization: the LLM only sees the "Active Slice" — the matched
entity type + top-k similar elements — not the full graph JSON.
"""

import os
import json
from typing import Any, Optional

from llama_index.llms.openai import OpenAI
from llama_index.core.llms import ChatMessage

import database as db

# ── LLM ────────────────────────────────────────────────────────────────────────

def _llm() -> OpenAI:
    return OpenAI(
        model="gpt-4o",
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=0.1,
    )


def _chat(system: str, user: str) -> str:
    llm = _llm()
    messages = [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=user),
    ]
    return llm.chat(messages).message.content.strip()


def _json_chat(system: str, user: str) -> Any:
    raw = _chat(system, user + "\n\nRespond ONLY with valid JSON. No markdown fences.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(cleaned)


# ── Intent parser ───────────────────────────────────────────────────────────────

PLANNER_SYSTEM = """
You are the reasoning engine for "Ramen", a Knowledge State Machine.
Ramen has two levels:

ONTOLOGY LEVEL:
  - Entity Types  (e.g. "Legal Power", "Real Estate Asset") — each needs a description
  - Relationship Types (e.g. "OWNED_BY", "SAME_AS") — each needs a description + from/to entity type names

ELEMENT LEVEL:
  - Elements — specific records (e.g. "Paco's Power of Attorney") belonging to an Entity Type
  - Each element has flexible fields; every field MUST have "value" AND "description"
  - Element Relationships — links between two elements via a Relationship Type

Parse the user's input and return a JSON object: { "actions": [...] }

Allowed action types:
  { "type": "create_entity_type",      "name": str, "description": str }
  { "type": "create_relationship_type","name": str, "description": str,
    "from_entity_type": str, "to_entity_type": str }
  { "type": "create_element",          "name": str, "entity_type": str,
    "fields": { "<field>": { "value": <any>, "description": str }, ... } }
  { "type": "update_element",          "name": str, "entity_type": str,
    "fields": { "<field>": { "value": <any>, "description": str }, ... } }
  { "type": "create_element_relationship",
    "from_element": str, "to_element": str, "relationship_type": str, "description": str }
  { "type": "query",   "question": str }
  { "type": "unknown", "message": str }

Rules:
- ALL descriptions are MANDATORY. Never leave them null or empty.
- Generate business descriptions for any field the user didn't describe.
- Emit ONLY JSON. No markdown fences. No extra text.
"""

def parse_intent(user_text: str, light_context: dict) -> dict:
    """
    Light context contains only entity/relationship type names — not the full graph.
    This keeps the prompt small and focused.
    """
    context = (
        f"Known entity types: {light_context.get('entity_type_names', [])}\n"
        f"Known relationship types: {light_context.get('relationship_type_names', [])}\n"
        f"Recent elements (sample): {light_context.get('recent_element_names', [])}"
    )
    user_msg = f"{context}\n\nUser input:\n{user_text}"
    return _json_chat(PLANNER_SYSTEM, user_msg)


def _build_light_context() -> dict:
    entities = db.list_entity_types()
    rel_types = db.list_relationship_types()
    elements = db.list_elements()
    return {
        "entity_type_names": [e["name"] for e in entities],
        "relationship_type_names": [r["name"] for r in rel_types],
        "recent_element_names": [el["name"] for el in elements[-20:]],
    }


# ── Step A: Ontology reconciliation via embeddings ─────────────────────────────

def reconcile_entity_type_semantic(
    name: str, description: str
) -> dict:
    """
    Returns:
      { verdict: "use_existing"|"synonym"|"new", match: <entity dict or None>, similarity: float }
    """
    embedding = db.embed(db._entity_embed_text(name, description))
    # Search with a low threshold to capture synonyms too
    matches = db.semantic_search_entity_types(embedding, threshold=0.65, count=3)

    if not matches:
        return {"verdict": "new", "match": None, "similarity": 0.0}

    best = matches[0]
    sim = best.get("similarity", 0.0)

    if sim >= 0.90:
        return {"verdict": "use_existing", "match": best, "similarity": sim}
    elif sim >= 0.70:
        return {"verdict": "synonym", "match": best, "similarity": sim}
    else:
        return {"verdict": "new", "match": None, "similarity": sim}


# ── Step B: Scoped element reconciliation via embeddings ───────────────────────

def reconcile_element_semantic(
    name: str, entity_type_id: int
) -> dict:
    """
    Returns:
      { verdict: "update"|"new", match: <element dict or None>, similarity: float }
    """
    embedding = db.embed(name)
    matches = db.semantic_search_elements_in_entity(
        embedding, entity_type_id, threshold=0.70, count=5
    )

    if not matches:
        return {"verdict": "new", "match": None, "similarity": 0.0}

    best = matches[0]
    sim = best.get("similarity", 0.0)

    if sim >= 0.85:
        return {"verdict": "update", "match": best, "similarity": sim}
    else:
        return {"verdict": "new", "match": best, "similarity": sim}


# ── Field description generator ────────────────────────────────────────────────

FIELD_DESC_SYSTEM = """
You are a business analyst documenting a knowledge graph.
Given an element name, its entity type, and a field name + value, write a concise
business description (1-2 sentences) explaining what this field represents.

Return JSON: { "description": "<business description>" }
"""

def generate_field_description(
    field_name: str,
    field_value: Any,
    element_name: str,
    entity_type_name: str,
) -> str:
    user_msg = (
        f'Entity type: "{entity_type_name}"\n'
        f'Element: "{element_name}"\n'
        f'Field: "{field_name}"\n'
        f"Value: {json.dumps(field_value)}"
    )
    result = _json_chat(FIELD_DESC_SYSTEM, user_msg)
    return result.get("description", f"The {field_name} of {element_name}.")


def enrich_fields(
    raw_fields: dict, element_name: str, entity_type_name: str
) -> dict:
    """Ensure every field has both 'value' and a non-empty 'description'."""
    enriched = {}
    for field_name, field_data in raw_fields.items():
        if isinstance(field_data, dict):
            value = field_data.get("value")
            desc = field_data.get("description") or ""
        else:
            value = field_data
            desc = ""

        if not desc:
            desc = generate_field_description(
                field_name, value, element_name, entity_type_name
            )
        enriched[field_name] = {"value": value, "description": desc}
    return enriched


# ── Update mode: detect new fields and enrich ──────────────────────────────────

def compute_update_delta(
    current_fields: dict, new_fields: dict, element_name: str, entity_type_name: str
) -> tuple[dict, list[str]]:
    """
    Compare current vs new fields.
    Returns (enriched_new_fields, list_of_new_key_names).
    """
    enriched = enrich_fields(new_fields, element_name, entity_type_name)
    new_keys = [k for k in enriched if k not in current_fields]
    return enriched, new_keys


# ── Query answerer ─────────────────────────────────────────────────────────────

QUERY_SYSTEM = """
You are a knowledge graph analyst for "Ramen". Answer the user's question
using the provided graph data. Be concise and use plain business language.
"""

def answer_query(question: str, active_slice: dict) -> str:
    user_msg = (
        f"Graph data:\n{json.dumps(active_slice, indent=2, default=str)}\n\n"
        f"Question: {question}"
    )
    return _chat(QUERY_SYSTEM, user_msg)


# ── Main orchestrator ──────────────────────────────────────────────────────────

def process_input(user_text: str) -> dict:
    """
    Main entry point called by app.py.

    Returns:
    {
      "actions":              list of executed/attempted actions,
      "pending_confirmation": bool,
      "message":              str — human-readable chat reply,
      "query_answer":         str | None,
      "mode":                 "create" | "update" | "query" | "confirm",
    }
    """
    light_ctx = _build_light_context()
    plan = parse_intent(user_text, light_ctx)
    actions = plan.get("actions", [])

    result = {
        "actions": actions,
        "pending_confirmation": False,
        "message": "",
        "query_answer": None,
        "mode": "create",
    }
    messages = []

    entity_type_cache: dict[str, int] = {
        e["name"].lower(): e["id"] for e in db.list_entity_types()
    }
    entity_name_cache: dict[int, str] = {
        v: k for k, v in entity_type_cache.items()
    }

    for action in actions:
        atype = action.get("type")

        # ── Query ──────────────────────────────────────────────────────────────
        if atype == "query":
            question = action.get("question", user_text)
            # Use a light slice for queries: just entity types + recent elements
            slice_data = {
                "entity_types": db.list_entity_types(),
                "relationship_types": db.list_relationship_types(),
                "elements": db.list_elements()[:30],
            }
            answer = answer_query(question, slice_data)
            result["query_answer"] = answer
            result["mode"] = "query"
            messages.append(f"**Answer:** {answer}")

        # ── Create Entity Type — Step A ─────────────────────────────────────
        elif atype == "create_entity_type":
            name = action["name"]
            description = action.get("description", "")
            check = reconcile_entity_type_semantic(name, description)

            if check["verdict"] == "use_existing":
                existing = check["match"]
                action["_used_existing"] = existing
                messages.append(
                    f"ℹ️ Using existing entity type **\"{existing['name']}\"** "
                    f"(similarity {check['similarity']:.0%}) instead of creating a duplicate."
                )
                # Update cache in case downstream actions need the id
                entity_type_cache[name.lower()] = existing["id"]

            elif check["verdict"] == "synonym":
                existing = check["match"]
                result["pending_confirmation"] = True
                result["mode"] = "confirm"
                action["_reconcile"] = check
                messages.append(
                    f"🤔 I found a similar category: **\"{existing['name']}\"** "
                    f"(similarity {check['similarity']:.0%}). Should I use it instead? "
                    f"Reply **'yes, use it'** or **'no, create new'**."
                )
            else:
                entity = db.create_entity_type(name, description)
                action["_created"] = entity
                entity_type_cache[name.lower()] = entity["id"]
                messages.append(
                    f"✅ Created entity type **\"{name}\"**.\n> {description}"
                )

        # ── Create Relationship Type ────────────────────────────────────────
        elif atype == "create_relationship_type":
            name = action["name"]
            from_id = entity_type_cache.get(action.get("from_entity_type", "").lower())
            to_id = entity_type_cache.get(action.get("to_entity_type", "").lower())

            if from_id is None or to_id is None:
                messages.append(
                    f"❌ Could not find entity types **\"{action.get('from_entity_type')}\"** "
                    f"or **\"{action.get('to_entity_type')}\"**. Create them first."
                )
            else:
                rel = db.create_relationship_type(
                    name, action["description"], from_id, to_id
                )
                action["_created"] = rel
                messages.append(
                    f"✅ Created relationship type **\"{name}\"** "
                    f"({action['from_entity_type']} → {action['to_entity_type']}).\n"
                    f"> {action['description']}"
                )

        # ── Create / Update Element — Steps B ─────────────────────────────
        elif atype in ("create_element", "update_element"):
            entity_type_name = action.get("entity_type", "")
            entity_type_id = entity_type_cache.get(entity_type_name.lower())

            if entity_type_id is None:
                messages.append(
                    f"❌ Entity type **\"{entity_type_name}\"** not found. Create it first."
                )
                continue

            element_name = action["name"]
            raw_fields = action.get("fields", {})

            # Step B — scoped semantic search
            check = reconcile_element_semantic(element_name, entity_type_id)

            if check["verdict"] == "update":
                # ── UPDATE MODE ─────────────────────────────────────────────
                result["mode"] = "update"
                matched_el = check["match"]
                element_id = matched_el["id"]
                current_fields = matched_el.get("fields") or {}

                enriched_new, new_keys = compute_update_delta(
                    current_fields, raw_fields, element_name, entity_type_name
                )
                updated = db.update_element_fields(element_id, enriched_new)
                action["_updated"] = updated
                action["_new_keys"] = new_keys

                sim_pct = f"{check['similarity']:.0%}"
                if new_keys:
                    key_list = ", ".join(f"`{k}`" for k in new_keys)
                    messages.append(
                        f"🔄 Updated **\"{matched_el['name']}\"** "
                        f"(matched at {sim_pct} similarity).\n"
                        f"New fields added: {key_list}"
                    )
                else:
                    messages.append(
                        f"🔄 **\"{matched_el['name']}\"** already has all the provided fields "
                        f"(matched at {sim_pct}). No changes needed."
                    )

            else:
                # ── INSERT MODE ─────────────────────────────────────────────
                result["mode"] = "create"
                enriched_fields = enrich_fields(raw_fields, element_name, entity_type_name)
                element = db.create_element(element_name, entity_type_id, enriched_fields)
                action["_created"] = element

                field_list = "\n".join(
                    f"  - **{k}**: `{v['value']}` — {v['description']}"
                    for k, v in enriched_fields.items()
                )
                hint = ""
                if check["match"]:
                    hint = (
                        f"\n💡 Tip: **\"{check['match']['name']}\"** is somewhat similar "
                        f"({check['similarity']:.0%}). Use SAME_AS to link them if related."
                    )
                messages.append(
                    f"✅ Created element **\"{element_name}\"** (type: {entity_type_name}).\n"
                    + (f"Fields:\n{field_list}" if field_list else "")
                    + hint
                )

        # ── Create Element Relationship ────────────────────────────────────
        elif atype == "create_element_relationship":
            all_elements = {e["name"].lower(): e["id"] for e in db.list_elements()}
            rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types()}

            from_id = all_elements.get(action.get("from_element", "").lower())
            to_id = all_elements.get(action.get("to_element", "").lower())
            rel_id = rel_map.get(action.get("relationship_type", "").lower())

            if from_id is None or to_id is None or rel_id is None:
                messages.append(
                    "❌ Could not resolve all elements or the relationship type. "
                    "Ensure they exist first."
                )
            else:
                rel = db.create_element_relationship(
                    from_id, to_id, rel_id, action["description"]
                )
                action["_created"] = rel
                messages.append(
                    f"✅ Linked **\"{action['from_element']}\"** → **\"{action['to_element']}\"** "
                    f"via **{action['relationship_type']}**.\n> {action['description']}"
                )

        # ── Unknown ────────────────────────────────────────────────────────
        elif atype == "unknown":
            messages.append(
                f"🤷 {action.get('message', 'I did not understand that. Please rephrase.')}"
            )

    result["message"] = "\n\n".join(messages) if messages else "No actions detected."
    return result
