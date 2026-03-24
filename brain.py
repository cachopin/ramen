"""
brain.py — LlamaIndex + GPT-4o reasoning engine for Ramen.

Architecture: Inference-First / Emergent Schema
  ─ Never blocks input because a type or relationship is unknown.
  ─ Zero-shot type generation: auto-creates Entity Types from semantic context.
  ─ Auto-creates Relationship Types inline with fuzzy dedup.
  ─ Implicit hierarchy inference: PART_OF, LOCATED_IN from narrative context.
  ─ Event-centric: sessions/audits/incidents become Nodes with metadata fields.
  ─ Attribute extraction: numbers, dates, locations parsed automatically.
  ─ Type-safe JSON parsing: LLM array output normalised to {"actions": [...]}.
  ─ Multi-match batch: delete/invert loop over ALL matching elements.
  ─ Correction Mode: A→B creation removes any conflicting B→A for hierarchy types.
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


# ── Safe JSON helpers ──────────────────────────────────────────────────────────

def _safe_parse_json(raw: str) -> Any:
    """
    Parse LLM raw text to Python.
    • Strips markdown fences.
    • Bare JSON array → {"actions": [...]}.
    • Never raises — {"actions": []} as last resort.
    """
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


# ── Intent parser (Emergent Schema edition) ────────────────────────────────────

PLANNER_SYSTEM = """
You are the reasoning engine for "Ramen", an Emergent Schema Knowledge Graph.

CORE DIRECTIVE — INFERENCE FIRST, NEVER BLOCK:
  - NEVER return "unknown" because an Entity Type or Relationship Type doesn't exist.
  - If a concept is new, INFER its type from context and emit a create_entity_type action
    BEFORE the create_element action. Do this automatically, every time.
  - The system will auto-create whatever is needed. Your job is to describe the world
    as fully as possible from the user's input.

ZERO-SHOT TYPE INFERENCE (examples):
  - "OSHA"           → Entity Type: "Regulatory Body"
  - "Training Session" → Entity Type: "Event"
  - "Gijon's Plant"  → Entity Type: "Facility"
  - "Safety Audit"   → Entity Type: "Event"
  - "Q2 2025"        → treat as a field value, not a node
  - "Juan"           → Entity Type: infer from context (Employee, Trainer, etc.)

IMPLICIT HIERARCHY & NESTING:
  - If entity A is mentioned inside/within/belonging to entity B, emit a
    create_element_relationship with PART_OF (A→B) or LOCATED_IN (A in B).
  - Example: "Gijon's plant of Textil Care" → plant LOCATED_IN Textil Care.
  - Example: "Hotels division of ILUNION" → Hotels PART_OF ILUNION.

EVENT-CENTRIC MODELING:
  - Sessions, audits, inspections, incidents, meetings = Nodes (Entity Type: "Event" or similar).
  - Extract as fields: date, location, participants (list), subject, outcome, duration, score.
  - Link the Event to its participants via "ATTENDED_BY", "CONDUCTED_AT", "INVOLVES".

ATTRIBUTE EXTRACTION (automatic, no fixed schema):
  - Numbers → field with value + description
  - Dates / periods → field with value + description
  - Locations → field OR a LOCATED_IN relationship node
  - Named people → either a field (participant) or a separate "Person" element

CONVERSATIONAL MEMORY:
  - Use conversation history to resolve pronouns ("them", "it", "those").
  - If user says "actually…", treat the previous assistant action as the target for correction.

BATCH / MULTI-ENTITY:
  - Multiple entities separated by "AND", "&", or commas → one action per entity.
  - "Hotels AND Vida Senior are PART_OF ILUNION" → two create_element_relationship actions.

HIERARCHY DIRECTION RULES (auto-apply, never ask):
  - PART_OF / BELONGS_TO / REPORTS_TO / LOCATED_IN → Child→Parent / Contained→Container
  - OWNS / CONTROLS / PARENT_OF / HAS / CONDUCTS → Parent→Child / Container→Contained

PRIORITY ORDER (emit these before create/update):
  1. invert_relationship  — "flipped", "wrong direction", "reverse it"
  2. delete_element       — "remove", "delete", "they left"
  3. delete_relationship  — "remove the link", "they are not part of"
  4. merge_elements       — "merge", "combine", "deduplicate"
  5. link_same_as         — "same as", "they are the same"

Return: { "actions": [ ... ] }

ALLOWED ACTION TYPES:

  { "type": "create_entity_type",
    "name": str,           ← any string — infer freely from context
    "description": str }   ← always required, minimum 1 sentence

  { "type": "create_relationship_type",
    "name": str,
    "description": str,
    "from_entity_type": str,
    "to_entity_type": str }

  { "type": "create_element",
    "name": str,
    "entity_type": str,    ← use the inferred type, even if not yet created
    "fields": {
      "<field_name>": { "value": <any>, "description": "<1 sentence>" },
      ...
    } }

  { "type": "update_element",  ← same shape as create_element }

  { "type": "create_element_relationship",
    "from_element": str,
    "to_element": str,
    "relationship_type": str,
    "description": str }

  { "type": "invert_relationship",
    "from_element": str, "to_element": str, "relationship_type": str }

  { "type": "delete_element",  "name": str, "entity_type": str (optional) }

  { "type": "delete_relationship",
    "from_element": str, "to_element": str, "relationship_type": str }

  { "type": "merge_elements",  "name": str }

  { "type": "link_same_as",    "element_a": str, "element_b": str }

  { "type": "query",           "question": str }

STRICT RULES:
  - ALL descriptions MANDATORY, minimum 1 sentence. Never null or empty.
  - Emit create_entity_type BEFORE the first create_element that uses it.
  - Emit create_relationship_type BEFORE the first create_element_relationship that uses it.
  - NEVER ask for IDs — always use names.
  - Emit ONLY JSON. No markdown. No extra text.
"""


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
    """Ask the LLM to produce a business description for an auto-created type."""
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
    """
    Returns (entity_type_id, was_created, display_name).

    Pipeline:
      1. Exact cache hit → return immediately.
      2. Partial / fuzzy cache key match → return existing.
      3. Semantic similarity ≥0.88 → reuse (silently update cache).
      4. Similarity 0.72–0.88 → still reuse (close enough to avoid proliferation).
      5. <0.72 → auto-create with an LLM-inferred description.
    """
    # 1. Exact cache lookup
    eid = _resolve_entity_type(name, cache)
    if eid is not None:
        return eid, False, name

    # 2. Semantic similarity check
    embedding = db.embed(db._entity_embed_text(name, ""))
    matches = db.semantic_search_entity_types(embedding, threshold=0.70, count=1)
    if matches and isinstance(matches[0], dict):
        sim = matches[0].get("similarity", 0.0)
        if sim >= 0.72:
            existing = matches[0]
            eid = existing.get("id")
            cache[name.lower()] = eid
            return eid, False, existing.get("name", name)

    # 3. Auto-create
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
    """
    Returns (rel_type_id, was_created).

    Pipeline:
      1. Exact name match (case-insensitive).
      2. Partial name match.
      3. Auto-create with LLM-inferred description.
    """
    rel_types = db.list_relationship_types()
    rel_map = {r["name"].lower(): r for r in rel_types}

    # Exact match
    if name.lower() in rel_map:
        return rel_map[name.lower()]["id"], False

    # Partial match (e.g. "part of" matches "PART_OF")
    normalised = name.lower().replace(" ", "_").replace("-", "_")
    for key, robj in rel_map.items():
        key_norm = key.replace(" ", "_").replace("-", "_")
        if normalised in key_norm or key_norm in normalised:
            return robj["id"], False

    # Auto-create
    description = _infer_description(
        name, "A relationship type in a business knowledge graph."
    )
    rel = db.create_relationship_type(name.upper(), description, from_type_id, to_type_id)
    return rel.get("id"), True


# ── Element / entity-type resolution helpers ───────────────────────────────────

def _resolve_elements(name: str, threshold: float = 0.70) -> list[dict]:
    if not name:
        return []
    return db.find_elements_by_name(name, threshold=threshold)


def _resolve_entity_type(name: str, cache: dict[str, int]) -> Optional[int]:
    if not name:
        return None
    if name.lower() in cache:
        return cache[name.lower()]
    # Partial match
    for key, eid in cache.items():
        if name.lower() in key or key in name.lower():
            return eid
    # Embedding fallback
    embedding = db.embed(name)
    matches = db.semantic_search_entity_types(embedding, threshold=0.65, count=1)
    if matches and isinstance(matches[0], dict):
        return matches[0].get("id")
    return None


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
            result = db.invert_relationship(el_a["id"], el_b["id"], rel_type_id)
            if result.get("inverted"):
                found_any = True
                parts.append(
                    f"🔀 **{rel_type_name or 'Relationship'}** now goes "
                    f"**\"{el_b['name']}\" → \"{el_a['name']}\"**"
                )
            else:
                # Try other direction automatically
                result2 = db.invert_relationship(el_b["id"], el_a["id"], rel_type_id)
                if result2.get("inverted"):
                    found_any = True
                    parts.append(
                        f"🔀 **{rel_type_name or 'Relationship'}** now goes "
                        f"**\"{el_a['name']}\" → \"{el_b['name']}\"**"
                    )

    if not found_any:
        return (
            f"ℹ️ No relationship found between **\"{from_name}\"** and **\"{to_name}\"** "
            f"in either direction."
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
        for target in candidates:
            db.delete_element(target["id"])
        return (
            f"🗑 **Deleted {len(candidates)} record(s) named \"{list(unique_names)[0]}\"** "
            f"and all their relationships."
        )
    else:
        target = candidates[0]
        db.delete_element(target["id"])
        hint = ", ".join(f'"{c["name"]}"' for c in candidates[1:3])
        return (
            f"🗑 **Deleted \"{target['name']}\"** and all its relationships.\n"
            + (f"ℹ️ Also found: {hint} — say 'delete them' if you meant those too." if hint else "")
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
    pairs_tried = []
    for el_a in all_from:
        for el_b in all_to:
            r = db.delete_relationship(el_a["id"], el_b["id"], rel_type_id)
            total_deleted += r.get("count", 0)
            pairs_tried.append(f"\"{el_a['name']}\" → \"{el_b['name']}\"")

    rel_label = rel_type_name or "relationship"
    if total_deleted:
        return (
            f"🗑 **Removed {total_deleted} \"{rel_label}\" link(s)** across: "
            + ", ".join(pairs_tried[:5])
        )
    return (
        f"ℹ️ No **\"{rel_label}\"** links found between "
        f"**\"{from_name}\"** and **\"{to_name}\"**."
    )


def handle_merge_elements(name: str) -> str:
    result = db.merge_elements_by_name(name)
    if not result["merged"]:
        candidates = result.get("candidates", [])
        reason = result.get("reason", "")
        if candidates:
            names = ", ".join(f'"{c["name"]}"' for c in candidates)
            return f"ℹ️ Found ({names}) but could not merge: {reason}"
        return f"❌ {reason}"

    survivor = result["survivor"]
    deleted_fmt = ", ".join(f'"{d}"' for d in result.get("deleted_names", []))
    return (
        f"⚡ **Merged {result['merged_count']} duplicate(s) into \"{survivor['name']}\".**\n"
        f"Removed: {deleted_fmt}\n"
        f"Survivor now has **{result['total_fields_after_merge']} field(s)**. "
        f"All relationships retargeted."
    )


def handle_link_same_as(element_a_name: str, element_b_name: str) -> str:
    candidates_a = _resolve_elements(element_a_name)
    candidates_b = _resolve_elements(element_b_name)

    if not candidates_a:
        return f"❌ Could not find element **\"{element_a_name}\"**."
    if not candidates_b:
        return f"❌ Could not find element **\"{element_b_name}\"**."

    el_a = candidates_a[0]
    el_b = candidates_b[0]

    if el_a["id"] == el_b["id"]:
        return (
            f"ℹ️ **\"{element_a_name}\"** and **\"{element_b_name}\"** "
            f"resolved to the same record — no link needed."
        )

    rel_type_id = db.get_or_create_same_as_rel_type(el_a["entity_type_id"])
    if rel_type_id is None:
        return "❌ Could not create SAME_AS relationship type."

    db.create_element_relationship(
        el_a["id"], el_b["id"], rel_type_id,
        f'"{el_a["name"]}" and "{el_b["name"]}" refer to the same real-world entity.',
    )
    return (
        f"🔗 **Linked \"{el_a['name']}\" ↔ \"{el_b['name']}\" via SAME_AS.**\n"
        f"Both records preserved. Say **'merge {el_a['name']}'** to consolidate."
    )


# ── Ontology reconciliation ────────────────────────────────────────────────────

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


# ── Field enrichment ───────────────────────────────────────────────────────────

FIELD_DESC_SYSTEM = (
    "You are a business analyst. Given an element name, entity type, field name and value, "
    "write a concise business description (1-2 sentences). "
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
    enriched = {}
    for field_name, field_data in raw_fields.items():
        if isinstance(field_data, dict):
            value = field_data.get("value")
            desc = field_data.get("description") or ""
        else:
            value = field_data
            desc = ""
        if not desc:
            desc = generate_field_description(field_name, value, element_name, entity_type_name)
        enriched[field_name] = {"value": value, "description": desc}
    return enriched


def compute_update_delta(
    current_fields: dict, new_fields: dict, element_name: str, entity_type_name: str
) -> tuple[dict, list[str]]:
    enriched = enrich_fields(new_fields, element_name, entity_type_name)
    new_keys = [k for k in enriched if k not in current_fields]
    return enriched, new_keys


# ── Query answerer ─────────────────────────────────────────────────────────────

QUERY_SYSTEM = (
    "You are a knowledge graph analyst for 'Ramen'. Answer the user's question "
    "using the provided data. Be concise and use plain business language."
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
    from_id: int,
    to_id: int,
    rel_type_id: int,
    rel_type_name: str,
    description: str,
) -> list[str]:
    """
    Create A→B, first removing any conflicting B→A for hierarchy types.
    Returns list of human-readable messages.
    """
    msgs = []
    if rel_type_name.lower().replace(" ", "_") in _HIERARCHY_REL_TYPES:
        conflict = db.delete_relationship(to_id, from_id, rel_type_id)
        if conflict.get("deleted"):
            msgs.append(
                f"⚠️ Removed conflicting reverse **{rel_type_name}** link "
                f"before creating the correct direction."
            )

    rel = db.create_element_relationship(from_id, to_id, rel_type_id, description)
    if rel:
        msgs.append("ok")
    else:
        msgs.append("❌ Failed to create relationship in the database.")
    return msgs


# ── Main orchestrator ──────────────────────────────────────────────────────────

def process_input(user_text: str, chat_history: Optional[list[dict]] = None) -> dict:
    """
    Inference-First entry point. Never blocks on missing types.

    chat_history: last N {"role","content"} turns — used for pronoun resolution.
    """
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

    # Entity type cache — updated throughout the action loop as types are created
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

        # ── Query ──────────────────────────────────────────────────────────
        elif atype == "query":
            result["mode"] = "query"
            slice_data = {
                "entity_types": db.list_entity_types(),
                "relationship_types": db.list_relationship_types(),
                "elements": db.list_elements()[:30],
            }
            answer = answer_query(action.get("question", user_text), slice_data)
            result["query_answer"] = answer
            messages.append(f"**Answer:** {answer}")

        # ── Create Entity Type (with emergent dedup) ───────────────────────
        elif atype == "create_entity_type":
            name = action.get("name", "")
            description = action.get("description", "") or _infer_description(name)

            entity_type_id, was_created, resolved_name = _auto_ensure_entity_type(
                name, entity_type_cache, context=description
            )

            if was_created:
                messages.append(
                    f"📋 **Registered new entity type \"{resolved_name}\".**\n"
                    f"> {description}"
                )
            else:
                messages.append(
                    f"ℹ️ Using existing entity type **\"{resolved_name}\"** — "
                    f"no duplicate created."
                )

        # ── Create Relationship Type (with auto-ensure) ────────────────────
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
                    f"({from_et} → {to_et}).\n"
                    f"> {action.get('description', '')}"
                )
            else:
                messages.append(
                    f"ℹ️ Using existing relationship type **\"{name.upper()}\"**."
                )

        # ── Create / Update Element (Inference-First — never blocks) ───────
        elif atype in ("create_element", "update_element"):
            entity_type_name = action.get("entity_type", "Unknown")
            element_name = action.get("name", "")
            raw_fields = action.get("fields", {})

            # Auto-ensure entity type — never blocks
            entity_type_id, type_was_created, resolved_type_name = _auto_ensure_entity_type(
                entity_type_name, entity_type_cache,
                context=f"Context: element '{element_name}' described by the user."
            )

            type_note = ""
            if type_was_created:
                type_note = (
                    f"📋 I've registered **\"{resolved_type_name}\"** as a new category. "
                    f"To complete this record, you can add more details about it anytime.\n"
                )

            # Reconcile: INSERT vs UPDATE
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
                        f"({sim_pct} match).\n"
                        f"Added fields: {key_list}"
                    )
                else:
                    messages.append(
                        type_note +
                        f"🔄 **\"{matched_el.get('name', element_name)}\"** ({sim_pct} match) "
                        f"already has all the provided fields. No changes needed."
                    )
            else:
                result["mode"] = "create"
                enriched_fields = enrich_fields(raw_fields, element_name, resolved_type_name)
                element = db.create_element(element_name, entity_type_id, enriched_fields)

                field_list = "\n".join(
                    f"  - **{k}**: `{v['value']}` — {v['description']}"
                    for k, v in enriched_fields.items()
                )

                # Fuzzy duplicate hint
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

        # ── Create Element Relationship (auto-ensure rel type + fuzzy elements)
        elif atype == "create_element_relationship":
            from_name = action.get("from_element", "")
            to_name = action.get("to_element", "")
            rel_type_name = action.get("relationship_type", "RELATED_TO")
            description = action.get("description", "")

            # Fuzzy element resolution
            from_candidates = _resolve_elements(from_name)
            to_candidates = _resolve_elements(to_name)

            if not from_candidates:
                messages.append(
                    f"⚠️ **\"{from_name}\"** not found yet. "
                    f"Create it first, then re-link."
                )
                continue
            if not to_candidates:
                messages.append(
                    f"⚠️ **\"{to_name}\"** not found yet. "
                    f"Create it first, then re-link."
                )
                continue

            el_from = from_candidates[0]
            el_to = to_candidates[0]

            # Auto-ensure relationship type — never blocks
            rel_id, rel_was_created = _auto_ensure_rel_type(
                rel_type_name,
                el_from.get("entity_type_id", 1),
                el_to.get("entity_type_id", 1),
            )

            rel_note = ""
            if rel_was_created:
                rel_note = (
                    f"📋 Registered new relationship type **\"{rel_type_name.upper()}\"**.\n"
                )

            sub_msgs = _smart_create_relationship(
                el_from["id"], el_to["id"], rel_id, rel_type_name,
                description or (
                    f"{el_from['name']} {rel_type_name} {el_to['name']}."
                ),
            )

            # Filter internal "ok" sentinel
            sub_msgs_display = [m for m in sub_msgs if m != "ok"]
            link_line = (
                f"✅ **\"{el_from['name']}\" → \"{el_to['name']}\"** "
                f"via **{rel_type_name.upper()}**"
            )
            messages.append(
                rel_note
                + link_line
                + ("\n" + "\n".join(sub_msgs_display) if sub_msgs_display else "")
            )

        # ── Unknown ────────────────────────────────────────────────────────
        elif atype == "unknown":
            messages.append(
                f"🤷 {action.get('message', 'I did not understand that. Please rephrase.')}"
            )

    result["message"] = "\n\n".join(messages) if messages else "No actions detected."
    return result
