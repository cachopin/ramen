"""
brain.py — LlamaIndex + GPT-4o reasoning engine for Ramen.

Core responsibilities:
1. Understand the two-level knowledge model (Ontology & Elements).
2. Run a reconciliation check before any INSERT:
   - Semantic dedup for entity types (synonyms → ask user)
   - Semantic dedup for elements (similar → suggest merge)
3. Auto-generate mandatory business descriptions for new fields.
4. Return structured actions for app.py to confirm/execute.
"""

import os
import json
from typing import Any

from llama_index.llms.openai import OpenAI
from llama_index.core.llms import ChatMessage

import database as db

# ── LLM setup ─────────────────────────────────────────────────────────────────

def _llm() -> OpenAI:
    return OpenAI(
        model="gpt-4o",
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=0.1,
    )


# ── Helpers ────────────────────────────────────────────────────────────────────

def _chat(system: str, user: str) -> str:
    llm = _llm()
    messages = [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=user),
    ]
    response = llm.chat(messages)
    return response.message.content.strip()


def _json_chat(system: str, user: str) -> Any:
    raw = _chat(system, user + "\n\nRespond ONLY with valid JSON. No markdown fences.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Try stripping triple-back-tick fences if the model adds them anyway
        cleaned = raw.strip().strip("```json").strip("```").strip()
        return json.loads(cleaned)


# ── Reconciliation: Ontology level ────────────────────────────────────────────

RECONCILE_ENTITY_SYSTEM = """
You are a knowledge-graph ontology expert.
Given a list of existing entity types and a proposed new entity type name,
determine whether the proposed name is:
  - "new"        : genuinely new, no overlap
  - "duplicate"  : exact or near-exact match with an existing type
  - "synonym"    : semantically similar but not identical — needs user confirmation

Return JSON:
{
  "verdict": "new" | "duplicate" | "synonym",
  "match_id": <int or null>,       // id of the best existing match (if any)
  "match_name": <str or null>,     // name of the best existing match (if any)
  "reason": "<one-sentence explanation>"
}
"""

def reconcile_entity_type(proposed_name: str) -> dict:
    existing = db.list_entity_types()
    if not existing:
        return {"verdict": "new", "match_id": None, "match_name": None, "reason": "No existing entity types."}
    
    user_msg = f"""
Existing entity types:
{json.dumps([{"id": e["id"], "name": e["name"], "description": e.get("description","")} for e in existing], indent=2)}

Proposed new entity type name: "{proposed_name}"
"""
    return _json_chat(RECONCILE_ENTITY_SYSTEM, user_msg)


# ── Reconciliation: Element level ─────────────────────────────────────────────

RECONCILE_ELEMENT_SYSTEM = """
You are a knowledge-graph data steward.
Given a list of existing elements (of the same entity type) and a proposed new element,
determine whether the proposed element is:
  - "new"      : genuinely new record
  - "duplicate": exact or near-exact match
  - "similar"  : similar enough that a merge should be suggested

Return JSON:
{
  "verdict": "new" | "duplicate" | "similar",
  "match_id": <int or null>,
  "match_name": <str or null>,
  "reason": "<one-sentence explanation>"
}
"""

def reconcile_element(proposed_name: str, entity_type_id: int) -> dict:
    existing = db.list_elements(entity_type_id=entity_type_id)
    if not existing:
        return {"verdict": "new", "match_id": None, "match_name": None, "reason": "No existing elements of this type."}
    
    user_msg = f"""
Existing elements of this entity type:
{json.dumps([{"id": e["id"], "name": e["name"]} for e in existing], indent=2)}

Proposed new element name: "{proposed_name}"
"""
    return _json_chat(RECONCILE_ELEMENT_SYSTEM, user_msg)


# ── Field description generator ───────────────────────────────────────────────

FIELD_DESC_SYSTEM = """
You are a business analyst documenting a knowledge graph.
Given an element name, its entity type, and a field name + value,
write a concise, clear business description (1-2 sentences) explaining
what this field represents in a real-world business context.

Return JSON:
{
  "description": "<business description>"
}
"""

def generate_field_description(
    field_name: str,
    field_value: Any,
    element_name: str,
    entity_type_name: str,
) -> str:
    user_msg = f"""
Entity type: "{entity_type_name}"
Element name: "{element_name}"
Field name: "{field_name}"
Field value: {json.dumps(field_value)}
"""
    result = _json_chat(FIELD_DESC_SYSTEM, user_msg)
    return result.get("description", f"Value of {field_name} for {element_name}.")


# ── Main intent parser + action planner ───────────────────────────────────────

PLANNER_SYSTEM = """
You are the reasoning engine for "Ramen", a Knowledge State Machine.
Ramen has two levels:

ONTOLOGY LEVEL:
  - Entity Types  (e.g. "Legal Power", "Real Estate Asset") — each needs a description
  - Relationship Types (e.g. "OWNED_BY") — each needs a description, from/to entity type names

ELEMENT LEVEL:
  - Elements — specific records (e.g. "Paco's Power of Attorney") belonging to an Entity Type
  - Each element has flexible fields; every field MUST have a "value" AND a "description"
  - Element Relationships — instances linking two elements via a Relationship Type

Your job: parse the user's free-text input and produce a JSON action plan.

Return a JSON object with key "actions" — an array of action objects.
Each action has a "type" field and type-specific fields:

Possible action types and their fields:
  { "type": "create_entity_type",     "name": str, "description": str }
  { "type": "create_relationship_type","name": str, "description": str, "from_entity_type": str, "to_entity_type": str }
  { "type": "create_element",         "name": str, "entity_type": str,
    "fields": { "<field_name>": { "value": <any>, "description": str }, ... } }
  { "type": "create_element_relationship",
    "from_element": str, "to_element": str, "relationship_type": str, "description": str }
  { "type": "query",                  "question": str }
  { "type": "unknown",                "message": str }

Rules:
- ALL descriptions are MANDATORY. Never leave them empty or null.
- For element fields, generate a clear business description if the user hasn't supplied one.
- If the input is ambiguous, emit type "unknown" with a clarifying message.
- Emit only the JSON — no markdown fences, no extra text.
"""

def parse_intent(user_text: str, graph_context: dict) -> dict:
    context_summary = f"""
Current graph state:
- Entity types: {[e['name'] for e in graph_context.get('ontology_entities', [])]}
- Relationship types: {[r['name'] for r in graph_context.get('ontology_relationships', [])]}
- Elements (sample): {[el['name'] for el in graph_context.get('elements', [])[:10]]}
"""
    user_msg = f"{context_summary}\n\nUser input:\n{user_text}"
    return _json_chat(PLANNER_SYSTEM, user_msg)


# ── Query answerer ─────────────────────────────────────────────────────────────

QUERY_SYSTEM = """
You are a knowledge graph analyst for "Ramen", a business Knowledge State Machine.
Answer the user's question using the graph data provided.
Be concise, accurate, and use plain business language.
"""

def answer_query(question: str, graph_context: dict) -> str:
    user_msg = f"""
Graph data:
{json.dumps(graph_context, indent=2, default=str)}

Question: {question}
"""
    return _chat(QUERY_SYSTEM, user_msg)


# ── Orchestrator ──────────────────────────────────────────────────────────────

def process_input(user_text: str) -> dict:
    """
    Main entry point called by app.py.

    Returns a dict:
    {
      "actions": [...],           # parsed action plan
      "reconciliation": {...},    # any reconciliation warnings
      "pending_confirmation": bool,
      "message": str,             # human-readable summary for the chat
      "query_answer": str | None  # if action is a query
    }
    """
    graph = db.get_full_graph()
    plan = parse_intent(user_text, graph)
    actions = plan.get("actions", [])

    result = {
        "actions": actions,
        "reconciliation": {},
        "pending_confirmation": False,
        "message": "",
        "query_answer": None,
        "graph": graph,
    }

    messages = []

    for action in actions:
        atype = action.get("type")

        # ── Query ──────────────────────────────────────────────────────────
        if atype == "query":
            answer = answer_query(action.get("question", user_text), graph)
            result["query_answer"] = answer
            messages.append(f"**Answer:** {answer}")

        # ── Create Entity Type ─────────────────────────────────────────────
        elif atype == "create_entity_type":
            check = reconcile_entity_type(action["name"])
            if check["verdict"] == "duplicate":
                result["reconciliation"]["entity_type"] = check
                result["pending_confirmation"] = True
                messages.append(
                    f"⚠️ Entity type **\"{action['name']}\"** appears to already exist as "
                    f"**\"{check['match_name']}\"** ({check['reason']}). No action taken — please clarify."
                )
            elif check["verdict"] == "synonym":
                result["reconciliation"]["entity_type"] = check
                result["pending_confirmation"] = True
                messages.append(
                    f"🤔 **\"{action['name']}\"** might be a synonym for **\"{check['match_name']}\"** "
                    f"({check['reason']}). Should I create it as a new type anyway? Reply 'yes, create it' to confirm."
                )
                action["_reconcile_check"] = check
            else:
                entity = db.create_entity_type(action["name"], action["description"])
                action["_created"] = entity
                messages.append(
                    f"✅ Created entity type **\"{action['name']}\"**.\n"
                    f"> {action['description']}"
                )

        # ── Create Relationship Type ────────────────────────────────────────
        elif atype == "create_relationship_type":
            entity_map = {e["name"].lower(): e["id"] for e in db.list_entity_types()}
            from_id = entity_map.get(action.get("from_entity_type", "").lower())
            to_id = entity_map.get(action.get("to_entity_type", "").lower())
            if from_id is None or to_id is None:
                messages.append(
                    f"❌ Could not find entity types **\"{action.get('from_entity_type')}\"** "
                    f"or **\"{action.get('to_entity_type')}\"**. Please create them first."
                )
            else:
                rel = db.create_relationship_type(
                    action["name"], action["description"], from_id, to_id
                )
                action["_created"] = rel
                messages.append(
                    f"✅ Created relationship type **\"{action['name']}\"** "
                    f"({action['from_entity_type']} → {action['to_entity_type']}).\n"
                    f"> {action['description']}"
                )

        # ── Create Element ─────────────────────────────────────────────────
        elif atype == "create_element":
            entity_map = {e["name"].lower(): e["id"] for e in db.list_entity_types()}
            entity_type_name = action.get("entity_type", "")
            entity_type_id = entity_map.get(entity_type_name.lower())

            if entity_type_id is None:
                messages.append(
                    f"❌ Entity type **\"{entity_type_name}\"** not found. "
                    f"Please create it first."
                )
                continue

            # Reconcile
            check = reconcile_element(action["name"], entity_type_id)
            if check["verdict"] == "duplicate":
                result["reconciliation"]["element"] = check
                result["pending_confirmation"] = True
                messages.append(
                    f"⚠️ Element **\"{action['name']}\"** appears to already exist as "
                    f"**\"{check['match_name']}\"**. No duplicate created."
                )
                continue
            elif check["verdict"] == "similar":
                result["reconciliation"]["element"] = check
                result["pending_confirmation"] = True
                messages.append(
                    f"🔀 **\"{action['name']}\"** is similar to existing element "
                    f"**\"{check['match_name']}\"** ({check['reason']}). "
                    f"Should I merge them or create a new record? Reply 'merge' or 'create new'."
                )
                action["_reconcile_check"] = check
                continue

            # Ensure all fields have descriptions
            raw_fields = action.get("fields", {})
            enriched_fields = {}
            for field_name, field_data in raw_fields.items():
                if isinstance(field_data, dict):
                    value = field_data.get("value")
                    desc = field_data.get("description") or ""
                else:
                    value = field_data
                    desc = ""

                if not desc:
                    desc = generate_field_description(
                        field_name, value, action["name"], entity_type_name
                    )
                enriched_fields[field_name] = {"value": value, "description": desc}

            element = db.create_element(action["name"], entity_type_id, enriched_fields)
            action["_created"] = element
            field_list = "\n".join(
                f"  - **{k}**: `{v['value']}` — {v['description']}"
                for k, v in enriched_fields.items()
            )
            messages.append(
                f"✅ Created element **\"{action['name']}\"** (type: {entity_type_name}).\n"
                + (f"Fields:\n{field_list}" if field_list else "")
            )

        # ── Create Element Relationship ────────────────────────────────────
        elif atype == "create_element_relationship":
            element_map = {e["name"].lower(): e["id"] for e in db.list_elements()}
            rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types()}

            from_id = element_map.get(action.get("from_element", "").lower())
            to_id = element_map.get(action.get("to_element", "").lower())
            rel_id = rel_map.get(action.get("relationship_type", "").lower())

            if from_id is None or to_id is None or rel_id is None:
                messages.append(
                    f"❌ Could not resolve elements or relationship type for this relationship. "
                    f"Ensure all referenced entities and elements exist first."
                )
            else:
                rel = db.create_element_relationship(
                    from_id, to_id, rel_id, action["description"]
                )
                action["_created"] = rel
                messages.append(
                    f"✅ Linked **\"{action['from_element']}\"** → **\"{action['to_element']}\"** "
                    f"via **{action['relationship_type']}**.\n"
                    f"> {action['description']}"
                )

        # ── Unknown ────────────────────────────────────────────────────────
        elif atype == "unknown":
            messages.append(f"🤷 {action.get('message', 'I did not understand that request.')}")

    result["message"] = "\n\n".join(messages) if messages else "No actions detected."
    return result
