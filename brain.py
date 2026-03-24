"""
brain.py — LlamaIndex + GPT-4o reasoning engine for Ramen.

Key capabilities:
  - Chat history (last 10 turns) for pronoun / context resolution.
  - Type-safe JSON parsing: LLM list output is normalised to {"actions": [...]}.
  - Multi-match batch processing: delete/invert loop over ALL matching elements.
  - Fuzzy element resolution: ILIKE then embedding — partial names always work.
  - Correction Mode: creating A→B automatically removes any conflicting B→A.
  - Directional hierarchy intelligence baked into the planner system prompt.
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
    Parse the LLM's raw text into Python.
    • Strips markdown fences if present.
    • If the result is a JSON array, wraps it as {"actions": [...]}.
    • Never raises on partial failures — returns {"actions": []} as last resort.
    """
    text = raw.strip()
    # Strip markdown fences
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    text = text.rstrip("`").strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"actions": []}

    # Normalize: LLM sometimes returns a bare list of actions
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
    """Full multi-turn chat including conversation history."""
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


# ── Element / entity-type resolution helpers ───────────────────────────────────

def _resolve_elements(name: str, threshold: float = 0.70) -> list[dict]:
    """
    Fuzzy element lookup: ILIKE first, then embedding fallback.
    Returns ALL matching elements (may be >1 for common names like "ILUNION").
    Callers iterate over the full list for batch operations.
    """
    if not name:
        return []
    return db.find_elements_by_name(name, threshold=threshold)


def _resolve_entity_type(name: str, cache: dict[str, int]) -> Optional[int]:
    """
    Try exact cache lookup first, then case-insensitive, then embedding fallback.
    """
    if not name:
        return None
    # Exact lowercase
    if name.lower() in cache:
        return cache[name.lower()]
    # Partial match within cache keys
    for key, eid in cache.items():
        if name.lower() in key or key in name.lower():
            return eid
    # Semantic fallback
    embedding = db.embed(name)
    matches = db.semantic_search_entity_types(embedding, threshold=0.65, count=1)
    if matches and isinstance(matches[0], dict):
        return matches[0].get("id")
    return None


# ── Intent parser ───────────────────────────────────────────────────────────────

PLANNER_SYSTEM = """
You are the reasoning engine for "Ramen", a Knowledge State Machine.
You receive full conversation history so you can resolve pronouns ("them", "it", "those"),
correct prior actions ("actually…"), and act on context from previous turns.

ONTOLOGY LEVEL:
  - Entity Types  (e.g. "Real Estate Asset", "Division", "Holding Company")
  - Relationship Types (e.g. "PART_OF", "OWNED_BY", "SAME_AS")

ELEMENT LEVEL:
  - Elements — specific records belonging to an Entity Type
  - Each element field MUST have "value" AND "description"
  - Element Relationships — directional links: { from_element → to_element }

HIERARCHY RULES (apply automatically — never ask the user):
  - PART_OF / BELONGS_TO / REPORTS_TO → direction is Child → Parent
    e.g. "Division PART_OF HoldingCompany" means from=Division, to=HoldingCompany
  - OWNS / CONTROLS / PARENT_OF / HAS → direction is Parent → Child
  - If A is a "Holding Company" and B is a "Division", PART_OF ALWAYS goes B→A.
  - If the user says a relationship is "flipped" or "wrong direction", emit invert_relationship.

CORRECTION HANDLING:
  - If the user says "actually…" or "that's wrong", treat the most recent assistant action
    as the target for correction. Use history to infer what needs to be fixed.
  - If the user says "both X and Y are PART_OF Z", emit TWO create_element_relationship
    actions — one for X→Z and one for Y→Z. Never collapse multiple entities into one action.

MULTI-ENTITY BATCH:
  - If the user mentions multiple entities separated by "AND", "and", "&", or commas,
    emit a SEPARATE action for each entity.
  - Example: "Hotels and Vida Senior are PART_OF ILUNION" →
      [ create_element_relationship(Hotels→ILUNION, PART_OF),
        create_element_relationship(Vida Senior→ILUNION, PART_OF) ]

Parse the user's latest message (using history for context) and return: { "actions": [...] }

PRIORITY ORDER — emit these before any create/update:
  1. invert_relationship  — "flipped", "wrong direction", "reverse it"
  2. delete_element       — "remove", "delete", "they left", applied to an element
  3. delete_relationship  — "remove the link", "they are not part of", "undo that relationship"
  4. merge_elements       — "merge", "combine", "deduplicate"
  5. link_same_as         — "same as", "they are the same", two distinct names

Allowed action types:

  { "type": "invert_relationship",
    "from_element": str, "to_element": str, "relationship_type": str }

  { "type": "delete_element", "name": str, "entity_type": str (optional) }

  { "type": "delete_relationship",
    "from_element": str, "to_element": str, "relationship_type": str }

  { "type": "merge_elements", "name": str }

  { "type": "link_same_as", "element_a": str, "element_b": str }

  { "type": "create_entity_type", "name": str, "description": str }

  { "type": "create_relationship_type", "name": str, "description": str,
    "from_entity_type": str, "to_entity_type": str }

  { "type": "create_element", "name": str, "entity_type": str,
    "fields": { "<field>": { "value": <any>, "description": str }, ... } }

  { "type": "update_element", "name": str, "entity_type": str,
    "fields": { "<field>": { "value": <any>, "description": str }, ... } }

  { "type": "create_element_relationship",
    "from_element": str, "to_element": str, "relationship_type": str, "description": str }

  { "type": "query",   "question": str }
  { "type": "unknown", "message": str }

Rules:
- ALL descriptions MANDATORY. Never null or empty.
- NEVER ask for IDs — always use names; the system resolves them.
- Use conversation history to resolve "them", "it", "those", "the previous one", etc.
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
        f"Known entity types: {light_context.get('entity_type_names', [])}\n"
        f"Known relationship types: {light_context.get('relationship_type_names', [])}\n"
        f"Recent elements (sample): {light_context.get('recent_element_names', [])}"
    )
    user_msg = f"{context}\n\nUser input:\n{user_text}"
    result = _json_chat_with_history(PLANNER_SYSTEM, history, user_msg)
    # Defensive: must always be a dict with "actions" key
    if not isinstance(result, dict):
        return {"actions": []}
    if "actions" not in result:
        return {"actions": []}
    return result


# ── Priority 1: Invert Relationship ───────────────────────────────────────────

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
                rel_label = rel_type_name or "relationship"
                parts.append(
                    f"🔀 **Inverted:** {rel_label} now goes "
                    f"**\"{el_b['name']}\" → \"{el_a['name']}\"**"
                )
            else:
                # Try the other direction automatically
                result2 = db.invert_relationship(el_b["id"], el_a["id"], rel_type_id)
                if result2.get("inverted"):
                    found_any = True
                    rel_label = rel_type_name or "relationship"
                    parts.append(
                        f"🔀 **Inverted:** {rel_label} now goes "
                        f"**\"{el_a['name']}\" → \"{el_b['name']}\"**"
                    )

    if not found_any:
        return (
            f"ℹ️ No relationship found between **\"{from_name}\"** and **\"{to_name}\"** "
            f"in either direction."
        )
    return "\n".join(parts)


# ── Priority 2: Delete Element ─────────────────────────────────────────────────

def handle_delete_element(name: str, entity_type_hint: str = "") -> str:
    candidates = _resolve_elements(name)

    if not candidates:
        return f"❌ No element found matching **\"{name}\"**."

    # If entity type hint provided, filter to that type first
    if entity_type_hint:
        entity_map = {e["name"].lower(): e["id"] for e in db.list_entity_types()}
        type_id = entity_map.get(entity_type_hint.lower())
        if type_id:
            typed = [c for c in candidates if c["entity_type_id"] == type_id]
            if typed:
                candidates = typed

    # If there's exactly one unambiguous match, delete it
    # If multiple with the same name, delete all of them
    unique_names = {c["name"] for c in candidates}
    if len(unique_names) == 1:
        deleted_names = []
        for target in candidates:
            db.delete_element(target["id"])
            deleted_names.append(target["name"])
        return (
            f"🗑 **Deleted {len(candidates)} record(s) named \"{list(unique_names)[0]}\"** "
            f"and all their relationships."
        )
    else:
        # Multiple distinct names matched — delete the closest one (first result)
        target = candidates[0]
        db.delete_element(target["id"])
        hint = ", ".join(f'"{c["name"]}"' for c in candidates[1:3])
        return (
            f"🗑 **Deleted \"{target['name']}\"** and all its relationships.\n"
            + (f"ℹ️ Also found: {hint} — say 'delete them' if you meant those too." if hint else "")
        )


# ── Priority 3: Delete Relationship ───────────────────────────────────────────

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


# ── Priority 4: Highlander Merge ──────────────────────────────────────────────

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


# ── Priority 5: Link SAME_AS ──────────────────────────────────────────────────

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


# ── Step A: Ontology reconciliation ───────────────────────────────────────────

def reconcile_entity_type_semantic(name: str, description: str) -> dict:
    embedding = db.embed(db._entity_embed_text(name, description))
    matches = db.semantic_search_entity_types(embedding, threshold=0.65, count=3)
    if not matches:
        return {"verdict": "new", "match": None, "similarity": 0.0}
    best = matches[0] if isinstance(matches[0], dict) else {}
    sim = best.get("similarity", 0.0)
    if sim >= 0.90:
        return {"verdict": "use_existing", "match": best, "similarity": sim}
    elif sim >= 0.70:
        return {"verdict": "synonym", "match": best, "similarity": sim}
    return {"verdict": "new", "match": None, "similarity": sim}


# ── Step B: Scoped element reconciliation ─────────────────────────────────────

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

FIELD_DESC_SYSTEM = """
You are a business analyst. Given an element name, entity type, field name and value,
write a concise business description (1-2 sentences).
Return JSON: { "description": "<business description>" }
"""


def generate_field_description(
    field_name: str, field_value: Any, element_name: str, entity_type_name: str
) -> str:
    user_msg = (
        f'Entity type: "{entity_type_name}"\nElement: "{element_name}"\n'
        f'Field: "{field_name}"\nValue: {json.dumps(field_value, default=str)}'
    )
    result = _json_chat(FIELD_DESC_SYSTEM, user_msg)
    # Guard: result must be a dict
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

QUERY_SYSTEM = """
You are a knowledge graph analyst for "Ramen". Answer the user's question
using the provided data. Be concise and use plain business language.
"""


def answer_query(question: str, active_slice: dict) -> str:
    user_msg = (
        f"Graph data:\n{json.dumps(active_slice, indent=2, default=str)}\n\n"
        f"Question: {question}"
    )
    return _chat(QUERY_SYSTEM, user_msg)


# ── Correction mode: smart relationship creation ───────────────────────────────

_HIERARCHY_REL_TYPES = {"part_of", "belongs_to", "reports_to", "owns", "controls", "parent_of", "has"}


def _smart_create_relationship(
    from_id: int,
    to_id: int,
    rel_type_id: int,
    rel_type_name: str,
    description: str,
) -> list[str]:
    """
    Before creating A→B, check if B→A already exists.
    For hierarchy relationship types: auto-delete the opposite direction first.
    Returns a list of human-readable message strings.
    """
    msgs = []
    is_hierarchy = rel_type_name.lower() in _HIERARCHY_REL_TYPES

    if is_hierarchy:
        # Remove conflicting opposite-direction link if it exists
        conflict = db.delete_relationship(to_id, from_id, rel_type_id)
        if conflict.get("deleted"):
            msgs.append(
                f"⚠️ Removed conflicting **reverse** {rel_type_name} link before creating the correct one."
            )

    rel = db.create_element_relationship(from_id, to_id, rel_type_id, description)
    if rel:
        msgs.append("✅ Link created.")
    else:
        msgs.append("❌ Failed to create relationship.")
    return msgs


# ── Main orchestrator ──────────────────────────────────────────────────────────

def process_input(user_text: str, chat_history: Optional[list[dict]] = None) -> dict:
    """
    Main entry point called by app.py.

    chat_history: last N {"role","content"} turns from st.session_state.messages.
                  Used for pronoun resolution, "actually…" corrections, etc.
    """
    history = (chat_history or [])[-10:]

    light_ctx = _build_light_context()

    # ── Parse intent — always returns a safe dict ──────────────────────────────
    try:
        plan = parse_intent(user_text, light_ctx, history)
    except Exception as e:
        plan = {"actions": [{"type": "unknown", "message": f"Planning error: {e}"}]}

    # Belt-and-suspenders guard: plan must be a dict with an "actions" list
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
    messages = []

    # Build entity-type cache once; fallback via fuzzy search inside handlers
    entity_type_cache: dict[str, int] = {
        e["name"].lower(): e["id"] for e in db.list_entity_types()
    }

    for action in actions:
        # Guard: action must be a dict
        if not isinstance(action, dict):
            continue
        atype = action.get("type")

        # ── PRIORITY 1: Invert relationship ────────────────────────────────
        if atype == "invert_relationship":
            result["mode"] = "invert"
            msg = handle_invert_relationship(
                action.get("from_element", ""),
                action.get("to_element", ""),
                action.get("relationship_type", ""),
            )
            action["_executed"] = True
            messages.append(msg)

        # ── PRIORITY 2: Delete element ─────────────────────────────────────
        elif atype == "delete_element":
            result["mode"] = "delete"
            msg = handle_delete_element(
                action.get("name", ""),
                action.get("entity_type", ""),
            )
            action["_executed"] = True
            messages.append(msg)

        # ── PRIORITY 3: Delete relationship ────────────────────────────────
        elif atype == "delete_relationship":
            result["mode"] = "delete"
            msg = handle_delete_relationship(
                action.get("from_element", ""),
                action.get("to_element", ""),
                action.get("relationship_type", ""),
            )
            action["_executed"] = True
            messages.append(msg)

        # ── PRIORITY 4: Merge elements ─────────────────────────────────────
        elif atype == "merge_elements":
            result["mode"] = "merge"
            msg = handle_merge_elements(action.get("name", ""))
            action["_executed"] = True
            messages.append(msg)

        # ── PRIORITY 5: Link SAME_AS ───────────────────────────────────────
        elif atype == "link_same_as":
            result["mode"] = "same_as"
            msg = handle_link_same_as(
                action.get("element_a", ""),
                action.get("element_b", ""),
            )
            action["_executed"] = True
            messages.append(msg)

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

        # ── Create Entity Type — Step A ────────────────────────────────────
        elif atype == "create_entity_type":
            name = action.get("name", "")
            description = action.get("description", "")
            check = reconcile_entity_type_semantic(name, description)

            if check["verdict"] == "use_existing":
                existing = check["match"] or {}
                entity_type_cache[name.lower()] = existing.get("id")
                action["_used_existing"] = existing
                messages.append(
                    f"ℹ️ Using existing entity type **\"{existing.get('name', name)}\"** "
                    f"({check['similarity']:.0%} match)."
                )
            elif check["verdict"] == "synonym":
                existing = check["match"] or {}
                result["pending_confirmation"] = True
                result["mode"] = "confirm"
                action["_reconcile"] = check
                messages.append(
                    f"🤔 Found similar category **\"{existing.get('name', name)}\"** "
                    f"({check['similarity']:.0%}). "
                    f"Reply **'yes, use it'** or **'no, create new'**."
                )
            else:
                entity = db.create_entity_type(name, description)
                action["_created"] = entity
                entity_type_cache[name.lower()] = entity.get("id")
                messages.append(f"✅ Created entity type **\"{name}\"**.\n> {description}")

        # ── Create Relationship Type ────────────────────────────────────────
        elif atype == "create_relationship_type":
            name = action.get("name", "")
            from_et = action.get("from_entity_type", "")
            to_et = action.get("to_entity_type", "")
            from_id = _resolve_entity_type(from_et, entity_type_cache)
            to_id = _resolve_entity_type(to_et, entity_type_cache)
            if from_id is None or to_id is None:
                messages.append(
                    f"❌ Entity types **\"{from_et}\"** or **\"{to_et}\"** not found. "
                    f"Create them first."
                )
            else:
                rel = db.create_relationship_type(
                    name, action.get("description", ""), from_id, to_id
                )
                action["_created"] = rel
                messages.append(
                    f"✅ Created relationship type **\"{name}\"** "
                    f"({from_et} → {to_et}).\n"
                    f"> {action.get('description', '')}"
                )

        # ── Create / Update Element — Step B ───────────────────────────────
        elif atype in ("create_element", "update_element"):
            entity_type_name = action.get("entity_type", "")
            entity_type_id = _resolve_entity_type(entity_type_name, entity_type_cache)
            if entity_type_id is None:
                messages.append(
                    f"❌ Entity type **\"{entity_type_name}\"** not found. Create it first."
                )
                continue

            element_name = action.get("name", "")
            raw_fields = action.get("fields", {})
            check = reconcile_element_semantic(element_name, entity_type_id)

            if check["verdict"] == "update":
                result["mode"] = "update"
                matched_el = check["match"] or {}
                element_id = matched_el.get("id")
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
                        f"🔄 Updated **\"{matched_el.get('name', element_name)}\"** "
                        f"({sim_pct} match).\n"
                        f"Added fields: {key_list}"
                    )
                else:
                    messages.append(
                        f"🔄 **\"{matched_el.get('name', element_name)}\"** ({sim_pct} match) "
                        f"already has all the provided fields. No changes needed."
                    )
            else:
                result["mode"] = "create"
                enriched_fields = enrich_fields(raw_fields, element_name, entity_type_name)
                element = db.create_element(element_name, entity_type_id, enriched_fields)
                action["_created"] = element
                field_list = "\n".join(
                    f"  - **{k}**: `{v['value']}` — {v['description']}"
                    for k, v in enriched_fields.items()
                )
                hint = ""
                if check.get("match"):
                    hint = (
                        f"\n💡 **\"{check['match'].get('name')}\"** is somewhat similar "
                        f"({check['similarity']:.0%}). "
                        f"Say **'merge {element_name}'** if same entity."
                    )
                messages.append(
                    f"✅ Created **\"{element_name}\"** (type: {entity_type_name}).\n"
                    + (f"Fields:\n{field_list}" if field_list else "")
                    + hint
                )

        # ── Create Element Relationship (with fuzzy lookup + correction mode) ──
        elif atype == "create_element_relationship":
            from_name = action.get("from_element", "")
            to_name = action.get("to_element", "")
            rel_type_name = action.get("relationship_type", "")
            description = action.get("description", "")

            # Fuzzy element resolution
            from_candidates = _resolve_elements(from_name)
            to_candidates = _resolve_elements(to_name)

            # Fuzzy relationship type resolution
            rel_types_all = db.list_relationship_types()
            rel_map = {r["name"].lower(): r for r in rel_types_all}
            rel_type_obj = rel_map.get(rel_type_name.lower())
            # Partial match fallback
            if rel_type_obj is None:
                for key, robj in rel_map.items():
                    if rel_type_name.lower() in key or key in rel_type_name.lower():
                        rel_type_obj = robj
                        break
            rel_id = rel_type_obj["id"] if rel_type_obj else None

            if not from_candidates:
                messages.append(
                    f"❌ Element **\"{from_name}\"** not found. Create it first."
                )
                continue
            if not to_candidates:
                messages.append(
                    f"❌ Element **\"{to_name}\"** not found. Create it first."
                )
                continue
            if rel_id is None:
                messages.append(
                    f"❌ Relationship type **\"{rel_type_name}\"** not found. Create it first."
                )
                continue

            el_from = from_candidates[0]
            el_to = to_candidates[0]

            sub_msgs = _smart_create_relationship(
                el_from["id"], el_to["id"], rel_id, rel_type_name, description
            )
            action["_executed"] = True

            # Build readable confirmation
            link_line = (
                f"✅ **\"{el_from['name']}\" → \"{el_to['name']}\"** "
                f"via **{rel_type_name}**"
            )
            sub_msgs_filtered = [m for m in sub_msgs if m != "✅ Link created."]
            if sub_msgs_filtered:
                messages.append(link_line + "\n" + "\n".join(sub_msgs_filtered))
            else:
                messages.append(link_line)

        # ── Unknown ────────────────────────────────────────────────────────
        elif atype == "unknown":
            messages.append(
                f"🤷 {action.get('message', 'I did not understand that. Please rephrase.')}"
            )

    result["message"] = "\n\n".join(messages) if messages else "No actions detected."
    return result
