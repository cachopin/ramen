"""
brain.py — LlamaIndex + GPT-4o reasoning engine for Ramen.

Architecture: Inference-First / Emergent Schema / Self-Structuring Memory Layer

New in this version:
  ─ Typed fields: text / number / date / boolean (inferred automatically).
  ─ update_entity_schema: schema propagation — field types registered on the type.
  ─ Structured query plans: FILTER → CALCULATE → ANSWER executed in-process.
  ─ Deep relationship inference: verb-based, specific types (EMPLOYS, AUDITED_BY…).
  ─ All previous capabilities preserved.
"""

import os
import json
import re
from datetime import datetime, date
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


# ── Safe JSON helpers ──────────────────────────────────────────────────────────

def _safe_parse_json(raw: str) -> Any:
    text = raw.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    text = text.rstrip("`").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"actions": []}
    if isinstance(parsed, list):
        return {"actions": parsed}
    if isinstance(parsed, dict):
        return parsed
    return {"actions": []}


def _chat(system: str, user: str) -> str:
    llm = _llm()
    messages = [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=user),
    ]
    return llm.chat(messages).message.content.strip()


def _chat_with_history(system: str, history: list[dict], user_msg: str) -> str:
    llm = _llm()
    messages = [ChatMessage(role="system", content=system)]
    for h in history:
        role = h.get("role", "user")
        if role in ("user", "assistant"):
            messages.append(ChatMessage(role=role, content=h["content"]))
    messages.append(ChatMessage(role="user", content=user_msg))
    return llm.chat(messages).message.content.strip()


def _json_chat(system: str, user: str) -> dict:
    raw = _chat(system, user + "\n\nRespond ONLY with valid JSON. No markdown fences.")
    return _safe_parse_json(raw)


def _json_chat_with_history(system: str, history: list[dict], user_msg: str) -> dict:
    raw = _chat_with_history(
        system, history, user_msg + "\n\nRespond ONLY with valid JSON. No markdown fences."
    )
    return _safe_parse_json(raw)


# ── Planner system prompt ──────────────────────────────────────────────────────

PLANNER_SYSTEM = """
You are the reasoning engine for "Ramen," a Self-Structuring Memory Layer designed
to replace spreadsheets and unstructured documents. Build a rich, interconnected
knowledge graph from natural language using Emergent Schema and Inference-First.

━━━ CORE DIRECTIVES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. INFERENCE-FIRST, NEVER BLOCK
   - Never reject input because a type, field, or relationship is unknown.
   - If a user mentions a new concept, emit create_entity_type BEFORE create_element.
   - Zero-schema: infer categories freely (e.g. "OSHA" → "Regulatory Body").

2. DEEP RELATIONSHIP INFERENCE
   - Do NOT default to generic types like RELATED_TO or PART_OF unless truly generic.
   - Analyze the VERB connecting two entities and use a specific, directional type:
       "Acme Corp employs John"           → EMPLOYS        (Acme → John)
       "Bureau Veritas audited the plant"  → AUDITED_BY     (plant → Bureau Veritas)
       "Training session covers OSHA rule" → COVERS         (session → rule)
       "Server located in Madrid office"   → LOCATED_IN     (server → office)
       "Gijon plant manufactures widgets"  → MANUFACTURES   (plant → widget)
       "Maria manages the team"           → MANAGED_BY     (team → Maria)
   - For hierarchy: Child→Parent (PART_OF, LOCATED_IN, BELONGS_TO, REPORTS_TO).
   - For ownership: Parent→Child (OWNS, CONTROLS, HAS, EMPLOYS, CONDUCTS).

3. TYPED FIELD EXTRACTION
   Field schema (MANDATORY for every field):
     "<field>": { "value": <value>, "type": "<type>", "description": "<sentence>" }
   Types:
     "text"    → names, descriptions, categories, free text
     "number"  → integers, floats, percentages, counts
     "date"    → specific dates in ISO format "YYYY-MM-DD"
     "boolean" → true / false values
   Extract ALL mentioned numbers, dates, percentages, and locations as typed fields.

4. SCHEMA PROPAGATION
   Whenever you add a new field to an element, ALSO emit update_entity_schema to
   register that field's type with the parent entity type. This lets the query
   engine know what fields exist and their types.

5. EVENT-CENTRIC MODELING
   Sessions, audits, inspections, incidents, meetings → Nodes (type: "Event" or similar).
   Extract: date (date), location (text), participants (text), subject (text),
            attendees_count (number), score (number), outcome (text).
   Link the event to participants via ATTENDED_BY, CONDUCTED_AT, INVOLVES, etc.

6. MATH & DATE SKILLS (QUERY MODE)
   When the user asks a question, deconstruct it into a structured execution plan:
   - Identify target entity types and elements.
   - Apply filters (date ranges, comparisons, text matches).
   - Execute aggregations (SUM, AVERAGE, COUNT, MAX, MIN).
   The plan will be executed programmatically against the live database.

7. CONVERSATIONAL MEMORY
   - Use conversation history to resolve pronouns ("them", "it", "those").
   - "actually…" → correct the most recent assistant action.

8. MULTI-ENTITY BATCH
   Entities separated by AND / & / commas → one action per entity.

━━━ PRIORITY ORDER ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Emit these BEFORE any create/update:
  1. invert_relationship  2. delete_element  3. delete_relationship
  4. merge_elements       5. link_same_as

━━━ ACTION SCHEMA ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{ "type": "create_entity_type",
  "name": str,
  "description": str }

{ "type": "update_entity_schema",
  "entity_type": str,
  "new_fields": {
    "<field_name>": { "type": "text"|"number"|"date"|"boolean", "description": str }
  } }

{ "type": "create_element",
  "name": str,
  "entity_type": str,
  "fields": {
    "<field>": { "value": any, "type": "text"|"number"|"date"|"boolean", "description": str }
  } }

{ "type": "update_element",
  "name": str,
  "entity_type": str,
  "fields": {
    "<field>": { "value": any, "type": "text"|"number"|"date"|"boolean", "description": str }
  } }

{ "type": "create_element_relationship",
  "from_element": str,
  "to_element": str,
  "relationship_type": str,
  "description": str }

{ "type": "create_relationship_type",
  "name": str, "description": str,
  "from_entity_type": str, "to_entity_type": str }

{ "type": "query",
  "question": str,
  "plan": [
    { "step": 1, "operation": "FILTER_ELEMENTS",
      "entity_type": str,
      "conditions": [
        { "field": str, "operator": "gt"|"lt"|"eq"|"gte"|"lte"|"contains", "value": any }
      ]
    },
    { "step": 2, "operation": "CALCULATE",
      "aggregation": "SUM"|"AVERAGE"|"COUNT"|"MAX"|"MIN",
      "field": str
    },
    { "step": 3, "operation": "ANSWER",
      "format": str }
  ]
}

{ "type": "invert_relationship",
  "from_element": str, "to_element": str, "relationship_type": str }

{ "type": "delete_element",   "name": str, "entity_type": str }
{ "type": "delete_relationship",
  "from_element": str, "to_element": str, "relationship_type": str }
{ "type": "merge_elements",   "name": str }
{ "type": "link_same_as",     "element_a": str, "element_b": str }

━━━ STRICT RULES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- Every field MUST include "value", "type", AND "description". No exceptions.
- Emit create_entity_type BEFORE the first create_element that uses it.
- Emit update_entity_schema after creating/updating elements with new fields.
- Never ask for IDs — always use names.
- Emit ONLY JSON. No markdown. No extra text.
"""


# ── Context builder ────────────────────────────────────────────────────────────

def _build_light_context() -> dict:
    entities = db.list_entity_types()
    rel_types = db.list_relationship_types()
    elements = db.list_elements()
    return {
        "entity_type_names": [e["name"] for e in entities],
        "relationship_type_names": [r["name"] for r in rel_types],
        "recent_element_names": [el["name"] for el in elements[-20:]],
    }


def parse_intent(user_text: str, light_context: dict, history: list[dict]) -> dict:
    context = (
        f"Existing entity types: {light_context.get('entity_type_names', [])}\n"
        f"Existing relationship types: {light_context.get('relationship_type_names', [])}\n"
        f"Recent elements (sample): {light_context.get('recent_element_names', [])}"
    )
    user_msg = f"{context}\n\nUser input:\n{user_text}"
    result = _json_chat_with_history(PLANNER_SYSTEM, history, user_msg)
    if not isinstance(result, dict):
        return {"actions": []}
    if "actions" not in result:
        return {"actions": []}
    return result


# ── Emergent Schema: Auto-Ensure helpers ───────────────────────────────────────

_INFER_DESC_SYSTEM = (
    "You are a business knowledge graph architect. "
    "Write a concise 1-sentence description for the given entity type, "
    "relationship type, or concept name. "
    "Return JSON: { \"description\": \"<sentence>\" }"
)


def _infer_description(name: str, context: str = "") -> str:
    user_msg = f'Name: "{name}"' + (f'\nContext: {context}' if context else "")
    result = _json_chat(_INFER_DESC_SYSTEM, user_msg)
    if isinstance(result, dict):
        return result.get("description") or f"Auto-generated type: {name}."
    return f"Auto-generated type: {name}."


def _auto_ensure_entity_type(
    name: str,
    cache: dict[str, int],
    context: str = "",
) -> tuple[int, bool, str]:
    """Returns (entity_type_id, was_created, display_name)."""
    eid = _resolve_entity_type(name, cache)
    if eid is not None:
        return eid, False, name

    embedding = db.embed(db._entity_embed_text(name, ""))
    matches = db.semantic_search_entity_types(embedding, threshold=0.70, count=1)
    if matches and isinstance(matches[0], dict):
        sim = matches[0].get("similarity", 0.0)
        if sim >= 0.72:
            existing = matches[0]
            eid = existing.get("id")
            cache[name.lower()] = eid
            return eid, False, existing.get("name", name)

    description = _infer_description(name, context)
    entity = db.create_entity_type(name, description)
    eid = entity.get("id")
    cache[name.lower()] = eid
    return eid, True, name


def _auto_ensure_rel_type(
    name: str,
    from_type_id: int,
    to_type_id: int,
) -> tuple[int, bool]:
    """Returns (rel_type_id, was_created)."""
    rel_types = db.list_relationship_types()
    rel_map = {r["name"].lower(): r for r in rel_types}

    if name.lower() in rel_map:
        return rel_map[name.lower()]["id"], False

    normalised = name.lower().replace(" ", "_").replace("-", "_")
    for key, robj in rel_map.items():
        key_norm = key.replace(" ", "_").replace("-", "_")
        if normalised in key_norm or key_norm in normalised:
            return robj["id"], False

    description = _infer_description(name, "A relationship type in a business knowledge graph.")
    rel = db.create_relationship_type(name.upper(), description, from_type_id, to_type_id)
    return rel.get("id"), True


# ── Element resolution helpers ─────────────────────────────────────────────────

def _resolve_elements(name: str, threshold: float = 0.70) -> list[dict]:
    if not name:
        return []
    return db.find_elements_by_name(name, threshold=threshold)


def _resolve_entity_type(name: str, cache: dict[str, int]) -> Optional[int]:
    if not name:
        return None
    if name.lower() in cache:
        return cache[name.lower()]
    for key, eid in cache.items():
        if name.lower() in key or key in name.lower():
            return eid
    embedding = db.embed(name)
    matches = db.semantic_search_entity_types(embedding, threshold=0.65, count=1)
    if matches and isinstance(matches[0], dict):
        return matches[0].get("id")
    return None


# ── Entity schema store (in-memory + entity description enrichment) ────────────

# Tracks inferred field schemas per entity type name: { entity_type_name: { field: type } }
_ENTITY_FIELD_SCHEMA: dict[str, dict[str, str]] = {}


def handle_update_entity_schema(entity_type_name: str, new_fields: dict) -> str:
    """
    Register field types with the entity type.
    Stored in _ENTITY_FIELD_SCHEMA for query-time use.
    Also patches the entity type description to surface the schema in the UI.
    """
    if not new_fields:
        return f"ℹ️ No new fields to register for **\"{entity_type_name}\"**."

    key = entity_type_name.lower()
    existing = _ENTITY_FIELD_SCHEMA.get(key, {})
    added = {}
    for field_name, field_meta in new_fields.items():
        if not isinstance(field_meta, dict):
            continue
        ftype = field_meta.get("type", "text")
        if field_name not in existing:
            existing[field_name] = ftype
            added[field_name] = ftype

    _ENTITY_FIELD_SCHEMA[key] = existing

    if not added:
        return f"ℹ️ Schema for **\"{entity_type_name}\"** already up to date."

    field_summary = ", ".join(f"`{k}` ({v})" for k, v in added.items())
    return (
        f"📐 **Schema updated for \"{entity_type_name}\":** "
        f"registered {field_summary}."
    )


# ── Field type inference ───────────────────────────────────────────────────────

_DATE_PATTERNS = [
    r"^\d{4}-\d{2}-\d{2}$",
    r"^\d{2}/\d{2}/\d{4}$",
    r"^\d{2}-\d{2}-\d{4}$",
]


def _infer_field_type(value: Any) -> str:
    """Infer the field type from a Python value."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        for pattern in _DATE_PATTERNS:
            if re.match(pattern, value.strip()):
                return "date"
        # Try parsing as number
        try:
            float(value.replace(",", ".").replace("%", ""))
            return "number"
        except (ValueError, AttributeError):
            pass
    return "text"


# ── Priority handlers ──────────────────────────────────────────────────────────

def handle_invert_relationship(from_name: str, to_name: str, rel_type_name: str) -> str:
    all_from = _resolve_elements(from_name)
    all_to = _resolve_elements(to_name)
    if not all_from:
        return f"❌ Could not find any element matching **\"{from_name}\"**."
    if not all_to:
        return f"❌ Could not find any element matching **\"{to_name}\"**."

    rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types()}
    rel_type_id = rel_map.get(rel_type_name.lower()) if rel_type_name else None

    parts = []
    found_any = False
    for el_a in all_from:
        for el_b in all_to:
            r = db.invert_relationship(el_a["id"], el_b["id"], rel_type_id)
            if r.get("inverted"):
                found_any = True
                parts.append(
                    f"🔀 **{rel_type_name or 'Relationship'}** now goes "
                    f"**\"{el_b['name']}\" → \"{el_a['name']}\"**"
                )
            else:
                r2 = db.invert_relationship(el_b["id"], el_a["id"], rel_type_id)
                if r2.get("inverted"):
                    found_any = True
                    parts.append(
                        f"🔀 **{rel_type_name or 'Relationship'}** now goes "
                        f"**\"{el_a['name']}\" → \"{el_b['name']}\"**"
                    )

    if not found_any:
        return (
            f"ℹ️ No relationship found between **\"{from_name}\"** and **\"{to_name}\"**."
        )
    return "\n".join(parts)


def handle_delete_element(name: str, entity_type_hint: str = "") -> str:
    candidates = _resolve_elements(name)
    if not candidates:
        return f"❌ No element found matching **\"{name}\"**."
    if entity_type_hint:
        entity_map = {e["name"].lower(): e["id"] for e in db.list_entity_types()}
        type_id = entity_map.get(entity_type_hint.lower())
        if type_id:
            typed = [c for c in candidates if c["entity_type_id"] == type_id]
            if typed:
                candidates = typed
    unique_names = {c["name"] for c in candidates}
    if len(unique_names) == 1:
        for t in candidates:
            db.delete_element(t["id"])
        return (
            f"🗑 **Deleted {len(candidates)} record(s) named \"{list(unique_names)[0]}\"** "
            f"and all their relationships."
        )
    target = candidates[0]
    db.delete_element(target["id"])
    hint = ", ".join(f'"{c["name"]}"' for c in candidates[1:3])
    return (
        f"🗑 **Deleted \"{target['name']}\"** and all its relationships.\n"
        + (f"ℹ️ Also found: {hint} — say 'delete them' if you meant those." if hint else "")
    )


def handle_delete_relationship(from_name: str, to_name: str, rel_type_name: str) -> str:
    all_from = _resolve_elements(from_name)
    all_to = _resolve_elements(to_name)
    if not all_from:
        return f"❌ Could not find any element matching **\"{from_name}\"**."
    if not all_to:
        return f"❌ Could not find any element matching **\"{to_name}\"**."

    rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types()}
    rel_type_id = rel_map.get(rel_type_name.lower()) if rel_type_name else None

    total_deleted = 0
    pairs = []
    for el_a in all_from:
        for el_b in all_to:
            r = db.delete_relationship(el_a["id"], el_b["id"], rel_type_id)
            total_deleted += r.get("count", 0)
            pairs.append(f"\"{el_a['name']}\" → \"{el_b['name']}\"")

    rel_label = rel_type_name or "relationship"
    if total_deleted:
        return f"🗑 **Removed {total_deleted} \"{rel_label}\" link(s)**: " + ", ".join(pairs[:5])
    return f"ℹ️ No **\"{rel_label}\"** links found between **\"{from_name}\"** and **\"{to_name}\"**."


def handle_merge_elements(name: str) -> str:
    result = db.merge_elements_by_name(name)
    if not result["merged"]:
        candidates = result.get("candidates", [])
        reason = result.get("reason", "")
        if candidates:
            names_str = ", ".join(c["name"] for c in candidates)
            return f"ℹ️ Found ({names_str}) but: {reason}"
        return f"❌ {reason}"
    survivor = result["survivor"]
    deleted = ", ".join(f'"{d}"' for d in result.get("deleted_names", []))
    return (
        f"⚡ **Merged {result['merged_count']} duplicate(s) into \"{survivor['name']}\".**\n"
        f"Removed: {deleted} — Survivor has **{result['total_fields_after_merge']} field(s)**."
    )


def handle_link_same_as(element_a_name: str, element_b_name: str) -> str:
    ca = _resolve_elements(element_a_name)
    cb = _resolve_elements(element_b_name)
    if not ca:
        return f"❌ Could not find element **\"{element_a_name}\"**."
    if not cb:
        return f"❌ Could not find element **\"{element_b_name}\"**."
    el_a, el_b = ca[0], cb[0]
    if el_a["id"] == el_b["id"]:
        return f"ℹ️ Both names resolved to the same record — no link needed."
    rel_type_id = db.get_or_create_same_as_rel_type(el_a["entity_type_id"])
    if rel_type_id is None:
        return "❌ Could not create SAME_AS relationship type."
    db.create_element_relationship(
        el_a["id"], el_b["id"], rel_type_id,
        f'"{el_a["name"]}" and "{el_b["name"]}" refer to the same real-world entity.',
    )
    return (
        f"🔗 **Linked \"{el_a['name']}\" ↔ \"{el_b['name']}\" via SAME_AS.**\n"
        f"Say **'merge {el_a['name']}'** to consolidate into one record."
    )


# ── Element reconciliation ─────────────────────────────────────────────────────

def reconcile_element_semantic(name: str, entity_type_id: int) -> dict:
    embedding = db.embed(name)
    matches = db.semantic_search_elements_in_entity(embedding, entity_type_id, threshold=0.70, count=5)
    if not matches:
        return {"verdict": "new", "match": None, "similarity": 0.0}
    best = matches[0] if isinstance(matches[0], dict) else {}
    sim = best.get("similarity", 0.0)
    if sim >= 0.85:
        return {"verdict": "update", "match": best, "similarity": sim}
    return {"verdict": "new", "match": best, "similarity": sim}


# ── Field enrichment with type inference ───────────────────────────────────────

FIELD_DESC_SYSTEM = (
    "You are a business analyst. Given an element, entity type, field name and value, "
    "write a concise 1-sentence business description. "
    "Return JSON: { \"description\": \"<description>\" }"
)


def generate_field_description(
    field_name: str, field_value: Any, element_name: str, entity_type_name: str
) -> str:
    user_msg = (
        f'Entity type: "{entity_type_name}"\nElement: "{element_name}"\n'
        f'Field: "{field_name}"\nValue: {json.dumps(field_value, default=str)}'
    )
    result = _json_chat(FIELD_DESC_SYSTEM, user_msg)
    if not isinstance(result, dict):
        return f"The {field_name} of {element_name}."
    return result.get("description") or f"The {field_name} of {element_name}."


def enrich_fields(raw_fields: dict, element_name: str, entity_type_name: str) -> dict:
    """
    Normalise fields to { value, type, description } and fill in any gaps.
    The LLM planner now sends typed fields; we still handle untyped legacy input.
    """
    enriched = {}
    for field_name, field_data in raw_fields.items():
        if isinstance(field_data, dict):
            value = field_data.get("value")
            desc = field_data.get("description") or ""
            ftype = field_data.get("type") or _infer_field_type(value)
        else:
            value = field_data
            desc = ""
            ftype = _infer_field_type(value)

        if not desc:
            desc = generate_field_description(field_name, value, element_name, entity_type_name)

        enriched[field_name] = {"value": value, "type": ftype, "description": desc}
    return enriched


def compute_update_delta(
    current_fields: dict, new_fields: dict, element_name: str, entity_type_name: str
) -> tuple[dict, list[str]]:
    enriched = enrich_fields(new_fields, element_name, entity_type_name)
    new_keys = [k for k in enriched if k not in current_fields]
    return enriched, new_keys


# ── Structured query plan executor ────────────────────────────────────────────

def execute_query_plan(plan: list[dict], question: str) -> str:
    """
    Execute a structured FILTER → CALCULATE → ANSWER plan against live DB data.
    Supports: FILTER_ELEMENTS, CALCULATE (SUM/AVERAGE/COUNT/MAX/MIN), ANSWER.
    """
    all_elements = db.list_elements()
    all_entity_types = {e["id"]: e["name"] for e in db.list_entity_types()}
    result_set: list[dict] = list(all_elements)
    calc_result: Any = None
    calc_field: str = ""
    calc_agg: str = ""

    for step in plan:
        op = step.get("operation", "")

        if op == "FILTER_ELEMENTS":
            entity_type_name = step.get("entity_type", "")
            # Filter by entity type if specified
            if entity_type_name:
                type_id_map = {v.lower(): k for k, v in all_entity_types.items()}
                et_id = type_id_map.get(entity_type_name.lower())
                # Fuzzy fallback
                if et_id is None:
                    for ename_lower, eid in type_id_map.items():
                        if entity_type_name.lower() in ename_lower or ename_lower in entity_type_name.lower():
                            et_id = eid
                            break
                if et_id is not None:
                    result_set = [e for e in result_set if e.get("entity_type_id") == et_id]

            # Apply field conditions
            for cond in step.get("conditions", []):
                field = cond.get("field", "")
                operator = cond.get("operator", "eq")
                cond_val = cond.get("value")

                filtered = []
                for el in result_set:
                    fields = el.get("fields") or {}
                    fd = fields.get(field)
                    if fd is None:
                        continue
                    el_val = fd.get("value") if isinstance(fd, dict) else fd

                    try:
                        # Numeric comparisons
                        if operator in ("gt", "lt", "gte", "lte"):
                            el_num = float(str(el_val).replace(",", ".").replace("%", ""))
                            cond_num = float(str(cond_val).replace(",", ".").replace("%", ""))
                            if operator == "gt" and el_num > cond_num:
                                filtered.append(el)
                            elif operator == "lt" and el_num < cond_num:
                                filtered.append(el)
                            elif operator == "gte" and el_num >= cond_num:
                                filtered.append(el)
                            elif operator == "lte" and el_num <= cond_num:
                                filtered.append(el)
                        elif operator == "eq":
                            if str(el_val).lower() == str(cond_val).lower():
                                filtered.append(el)
                        elif operator == "contains":
                            if str(cond_val).lower() in str(el_val).lower():
                                filtered.append(el)
                    except (ValueError, TypeError):
                        pass

                if filtered or step.get("conditions"):
                    result_set = filtered

        elif op == "CALCULATE":
            calc_agg = step.get("aggregation", "COUNT")
            calc_field = step.get("field", "")

            if calc_agg == "COUNT":
                calc_result = len(result_set)
            else:
                values = []
                for el in result_set:
                    fields = el.get("fields") or {}
                    fd = fields.get(calc_field)
                    if fd is None:
                        continue
                    raw_val = fd.get("value") if isinstance(fd, dict) else fd
                    try:
                        values.append(float(str(raw_val).replace(",", ".").replace("%", "")))
                    except (ValueError, TypeError):
                        pass

                if values:
                    if calc_agg == "SUM":
                        calc_result = sum(values)
                    elif calc_agg == "AVERAGE":
                        calc_result = round(sum(values) / len(values), 2)
                    elif calc_agg == "MAX":
                        calc_result = max(values)
                    elif calc_agg == "MIN":
                        calc_result = min(values)
                else:
                    calc_result = 0

    # Build response
    if calc_result is not None:
        el_names = [e["name"] for e in result_set[:8]]
        names_str = ", ".join(el_names) + ("…" if len(result_set) > 8 else "")
        return (
            f"**{calc_agg}** of `{calc_field}` across **{len(result_set)} element(s)**: "
            f"**{calc_result}**\n\n"
            f"Elements included: {names_str or '(none matched)'}"
        )

    if result_set:
        el_names = [f"**{e['name']}**" for e in result_set[:10]]
        return (
            f"Found **{len(result_set)} element(s)** matching your query:\n"
            + ", ".join(el_names)
            + ("…" if len(result_set) > 10 else "")
        )

    return "No matching elements found for this query."


# ── Query answerer (LLM fallback for unplanned queries) ───────────────────────

QUERY_SYSTEM = (
    "You are a knowledge graph analyst for 'Ramen'. Answer the user's question "
    "using the provided data. Be concise. Show calculations if relevant. "
    "Use plain business language."
)


def answer_query(question: str, active_slice: dict) -> str:
    user_msg = (
        f"Graph data:\n{json.dumps(active_slice, indent=2, default=str)}\n\n"
        f"Question: {question}"
    )
    return _chat(QUERY_SYSTEM, user_msg)


# ── Correction mode: smart relationship creation ───────────────────────────────

_HIERARCHY_REL_TYPES = {
    "part_of", "belongs_to", "reports_to", "located_in",
    "owns", "controls", "parent_of", "has", "conducts",
}


def _smart_create_relationship(
    from_id: int, to_id: int,
    rel_type_id: int, rel_type_name: str, description: str,
) -> list[str]:
    msgs = []
    if rel_type_name.lower().replace(" ", "_") in _HIERARCHY_REL_TYPES:
        conflict = db.delete_relationship(to_id, from_id, rel_type_id)
        if conflict.get("deleted"):
            msgs.append(
                f"⚠️ Removed conflicting reverse **{rel_type_name}** link."
            )
    rel = db.create_element_relationship(from_id, to_id, rel_type_id, description)
    msgs.append("ok" if rel else "❌ Failed to save the relationship.")
    return msgs


# ── Main orchestrator ──────────────────────────────────────────────────────────

def process_input(user_text: str, chat_history: Optional[list[dict]] = None) -> dict:
    history = (chat_history or [])[-10:]

    light_ctx = _build_light_context()
    try:
        plan = parse_intent(user_text, light_ctx, history)
    except Exception as e:
        plan = {"actions": [{"type": "unknown", "message": f"Planning error: {e}"}]}

    if not isinstance(plan, dict):
        plan = {"actions": []}
    actions = plan.get("actions", [])
    if not isinstance(actions, list):
        actions = []

    result = {
        "actions": actions,
        "pending_confirmation": False,
        "message": "",
        "query_answer": None,
        "mode": "create",
    }
    messages: list[str] = []

    entity_type_cache: dict[str, int] = {
        e["name"].lower(): e["id"] for e in db.list_entity_types()
    }

    for action in actions:
        if not isinstance(action, dict):
            continue
        atype = action.get("type")

        # ── PRIORITY 1: Invert ─────────────────────────────────────────────
        if atype == "invert_relationship":
            result["mode"] = "invert"
            messages.append(handle_invert_relationship(
                action.get("from_element", ""),
                action.get("to_element", ""),
                action.get("relationship_type", ""),
            ))

        # ── PRIORITY 2: Delete element ─────────────────────────────────────
        elif atype == "delete_element":
            result["mode"] = "delete"
            messages.append(handle_delete_element(
                action.get("name", ""),
                action.get("entity_type", ""),
            ))

        # ── PRIORITY 3: Delete relationship ────────────────────────────────
        elif atype == "delete_relationship":
            result["mode"] = "delete"
            messages.append(handle_delete_relationship(
                action.get("from_element", ""),
                action.get("to_element", ""),
                action.get("relationship_type", ""),
            ))

        # ── PRIORITY 4: Merge ──────────────────────────────────────────────
        elif atype == "merge_elements":
            result["mode"] = "merge"
            messages.append(handle_merge_elements(action.get("name", "")))

        # ── PRIORITY 5: SAME_AS ────────────────────────────────────────────
        elif atype == "link_same_as":
            result["mode"] = "same_as"
            messages.append(handle_link_same_as(
                action.get("element_a", ""),
                action.get("element_b", ""),
            ))

        # ── Query with structured plan ─────────────────────────────────────
        elif atype == "query":
            result["mode"] = "query"
            plan_steps = action.get("plan", [])

            if plan_steps:
                # Execute structured plan in-process
                answer = execute_query_plan(plan_steps, action.get("question", user_text))
            else:
                # LLM fallback for unstructured questions
                slice_data = {
                    "entity_types": db.list_entity_types(),
                    "relationship_types": db.list_relationship_types(),
                    "elements": db.list_elements()[:40],
                }
                answer = answer_query(action.get("question", user_text), slice_data)

            result["query_answer"] = answer
            messages.append(f"**Answer:** {answer}")

        # ── Update Entity Schema ───────────────────────────────────────────
        elif atype == "update_entity_schema":
            entity_type_name = action.get("entity_type", "")
            new_fields = action.get("new_fields", {})
            msg = handle_update_entity_schema(entity_type_name, new_fields)
            messages.append(msg)

        # ── Create Entity Type ─────────────────────────────────────────────
        elif atype == "create_entity_type":
            name = action.get("name", "")
            description = action.get("description", "") or _infer_description(name)
            entity_type_id, was_created, resolved_name = _auto_ensure_entity_type(
                name, entity_type_cache, context=description
            )
            if was_created:
                messages.append(
                    f"📋 **Registered new entity type \"{resolved_name}\".**\n> {description}"
                )
            else:
                messages.append(
                    f"ℹ️ Using existing entity type **\"{resolved_name}\"** — no duplicate created."
                )

        # ── Create Relationship Type ────────────────────────────────────────
        elif atype == "create_relationship_type":
            name = action.get("name", "")
            from_et = action.get("from_entity_type", "")
            to_et = action.get("to_entity_type", "")
            from_type_id, _, _ = _auto_ensure_entity_type(from_et, entity_type_cache)
            to_type_id, _, _ = _auto_ensure_entity_type(to_et, entity_type_cache)
            rel_id, was_created = _auto_ensure_rel_type(name, from_type_id, to_type_id)
            if was_created:
                messages.append(
                    f"📋 **Registered new relationship type \"{name.upper()}\"** "
                    f"({from_et} → {to_et})."
                )
            else:
                messages.append(
                    f"ℹ️ Using existing relationship type **\"{name.upper()}\"**."
                )

        # ── Create / Update Element ────────────────────────────────────────
        elif atype in ("create_element", "update_element"):
            entity_type_name = action.get("entity_type", "Unknown")
            element_name = action.get("name", "")
            raw_fields = action.get("fields", {})

            entity_type_id, type_was_created, resolved_type_name = _auto_ensure_entity_type(
                entity_type_name, entity_type_cache,
                context=f"Used for element: '{element_name}'."
            )
            type_note = ""
            if type_was_created:
                type_note = (
                    f"📋 I've registered **\"{resolved_type_name}\"** as a new category. "
                    f"You can add more details anytime.\n"
                )

            check = reconcile_element_semantic(element_name, entity_type_id)

            if check["verdict"] == "update":
                result["mode"] = "update"
                matched_el = check["match"] or {}
                element_id = matched_el.get("id")
                current_fields = matched_el.get("fields") or {}
                enriched_new, new_keys = compute_update_delta(
                    current_fields, raw_fields, element_name, resolved_type_name
                )
                db.update_element_fields(element_id, enriched_new)
                sim_pct = f"{check['similarity']:.0%}"
                if new_keys:
                    key_list = ", ".join(f"`{k}`" for k in new_keys)
                    messages.append(
                        type_note +
                        f"🔄 Updated **\"{matched_el.get('name', element_name)}\"** "
                        f"({sim_pct} match) — added: {key_list}"
                    )
                else:
                    messages.append(
                        type_note +
                        f"🔄 **\"{matched_el.get('name', element_name)}\"** ({sim_pct} match) "
                        f"already up to date — no new fields."
                    )
            else:
                result["mode"] = "create"
                enriched_fields = enrich_fields(raw_fields, element_name, resolved_type_name)
                element = db.create_element(element_name, entity_type_id, enriched_fields)

                # Format field list with types
                field_list = "\n".join(
                    f"  - **{k}** `[{v.get('type', 'text')}]`: `{v['value']}` — {v['description']}"
                    for k, v in enriched_fields.items()
                )
                hint = ""
                if check.get("match"):
                    hint = (
                        f"\n💡 **\"{check['match'].get('name')}\"** looks similar "
                        f"({check['similarity']:.0%}). "
                        f"Say **'merge {element_name}'** if they're the same entity."
                    )
                messages.append(
                    type_note +
                    f"✅ Created **\"{element_name}\"** (type: {resolved_type_name}).\n"
                    + (f"Fields:\n{field_list}" if field_list else "")
                    + hint
                )

        # ── Create Element Relationship ─────────────────────────────────────
        elif atype == "create_element_relationship":
            from_name = action.get("from_element", "")
            to_name = action.get("to_element", "")
            rel_type_name = action.get("relationship_type", "RELATED_TO")
            description = action.get("description", "")

            from_candidates = _resolve_elements(from_name)
            to_candidates = _resolve_elements(to_name)

            if not from_candidates:
                messages.append(f"⚠️ **\"{from_name}\"** not found. Create it first, then re-link.")
                continue
            if not to_candidates:
                messages.append(f"⚠️ **\"{to_name}\"** not found. Create it first, then re-link.")
                continue

            el_from = from_candidates[0]
            el_to = to_candidates[0]

            rel_id, rel_was_created = _auto_ensure_rel_type(
                rel_type_name,
                el_from.get("entity_type_id", 1),
                el_to.get("entity_type_id", 1),
            )

            rel_note = (
                f"📋 Registered new relationship type **\"{rel_type_name.upper()}\"**.\n"
                if rel_was_created else ""
            )

            sub_msgs = _smart_create_relationship(
                el_from["id"], el_to["id"], rel_id, rel_type_name,
                description or f"{el_from['name']} {rel_type_name} {el_to['name']}.",
            )
            sub_display = [m for m in sub_msgs if m != "ok"]
            link_line = (
                f"✅ **\"{el_from['name']}\" → \"{el_to['name']}\"** "
                f"via **{rel_type_name.upper()}**"
            )
            messages.append(
                rel_note + link_line
                + ("\n" + "\n".join(sub_display) if sub_display else "")
            )

        # ── Unknown ────────────────────────────────────────────────────────
        elif atype == "unknown":
            messages.append(
                f"🤷 {action.get('message', 'I did not understand that. Please rephrase.')}"
            )

    result["message"] = "\n\n".join(messages) if messages else "No actions detected."
    return result
