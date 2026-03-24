"""
brain.py — LlamaIndex + GPT-4o reasoning engine for Ramen.

Key capabilities:
  - Chat history (last 10 turns) fed to the LLM for pronoun/context resolution.
  - "actually…" / correction handling via history-aware replanning.
  - Priority intents: merge, link_same_as, delete_element, delete_relationship, invert_relationship.
  - Two-Step Reconciliation Funnel for create/update.
  - Directional hierarchy intelligence (PART_OF: Child→Parent, etc.).
  - Action first, explanation second.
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


def _chat_with_history(system: str, history: list[dict], user_msg: str) -> str:
    """
    Build a full multi-turn chat with history for pronoun + context resolution.
    history: list of {"role": "user"|"assistant", "content": str}
    """
    llm = _llm()
    messages = [ChatMessage(role="system", content=system)]
    for h in history:
        role = h.get("role", "user")
        if role in ("user", "assistant"):
            messages.append(ChatMessage(role=role, content=h["content"]))
    messages.append(ChatMessage(role="user", content=user_msg))
    return llm.chat(messages).message.content.strip()


def _json_chat(system: str, user: str) -> Any:
    raw = _chat(system, user + "\n\nRespond ONLY with valid JSON. No markdown fences.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(cleaned)


def _json_chat_with_history(system: str, history: list[dict], user_msg: str) -> Any:
    raw = _chat_with_history(
        system, history, user_msg + "\n\nRespond ONLY with valid JSON. No markdown fences."
    )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(cleaned)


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
  - If the user says a relationship is "flipped" or "wrong direction", emit invert_relationship.
  - If A is a HoldingCompany and B is a Division, PART_OF goes B→A automatically.

CORRECTION HANDLING:
  - If the user says "actually…" or "that's wrong", treat the most recent assistant action
    as the target for correction. Use history to infer what needs to be fixed.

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
    → Swap the direction of an existing relationship.

  { "type": "delete_element", "name": str, "entity_type": str (optional) }
    → Delete an element and all its relationships. Use name, never an ID.

  { "type": "delete_relationship",
    "from_element": str, "to_element": str, "relationship_type": str }
    → Remove a specific directional link.

  { "type": "merge_elements", "name": str }
    → Highlander merge: all elements matching `name` → one survivor.

  { "type": "link_same_as", "element_a": str, "element_b": str }
    → SAME_AS link between two distinct elements.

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
    return _json_chat_with_history(PLANNER_SYSTEM, history, user_msg)


# ── Priority: Invert Relationship ─────────────────────────────────────────────

def handle_invert_relationship(
    from_name: str, to_name: str, rel_type_name: str
) -> str:
    candidates_a = db.find_elements_by_name(from_name)
    candidates_b = db.find_elements_by_name(to_name)

    if not candidates_a:
        return f"❌ Could not find element **\"{from_name}\"**."
    if not candidates_b:
        return f"❌ Could not find element **\"{to_name}\"**."

    el_a = candidates_a[0]
    el_b = candidates_b[0]

    rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types()}
    rel_type_id = rel_map.get(rel_type_name.lower()) if rel_type_name else None

    result = db.invert_relationship(el_a["id"], el_b["id"], rel_type_id)

    if result["inverted"]:
        rel_label = rel_type_name or "relationship"
        return (
            f"🔀 **Inverted:** {rel_label} now goes "
            f"**\"{el_b['name']}\" → \"{el_a['name']}\"** (was the opposite)."
        )
    return f"ℹ️ {result.get('reason', 'Could not invert.')}"


# ── Priority: Delete Element ───────────────────────────────────────────────────

def handle_delete_element(name: str, entity_type_hint: str = "") -> str:
    candidates = db.find_elements_by_name(name)

    if not candidates:
        return f"❌ No element found matching **\"{name}\"**."

    # If there's an entity type hint, prefer elements of that type
    if entity_type_hint:
        entity_map = {e["name"].lower(): e["id"] for e in db.list_entity_types()}
        type_id = entity_map.get(entity_type_hint.lower())
        if type_id:
            typed = [c for c in candidates if c["entity_type_id"] == type_id]
            if typed:
                candidates = typed

    target = candidates[0]
    result = db.delete_element(target["id"])
    return (
        f"🗑 **Deleted element \"{target['name']}\"** "
        f"and all its relationships."
    )


# ── Priority: Delete Relationship ─────────────────────────────────────────────

def handle_delete_relationship(
    from_name: str, to_name: str, rel_type_name: str
) -> str:
    candidates_a = db.find_elements_by_name(from_name)
    candidates_b = db.find_elements_by_name(to_name)

    if not candidates_a:
        return f"❌ Could not find element **\"{from_name}\"**."
    if not candidates_b:
        return f"❌ Could not find element **\"{to_name}\"**."

    el_a = candidates_a[0]
    el_b = candidates_b[0]

    rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types()}
    rel_type_id = rel_map.get(rel_type_name.lower()) if rel_type_name else None

    result = db.delete_relationship(el_a["id"], el_b["id"], rel_type_id)

    if result["deleted"]:
        rel_label = rel_type_name or "relationship"
        return (
            f"🗑 **Removed {result['count']} \"{rel_label}\" link(s)** "
            f"from **\"{el_a['name']}\"** → **\"{el_b['name']}\"**."
        )
    return f"ℹ️ {result.get('reason', 'No relationship deleted.')}"


# ── Priority: Highlander Merge ────────────────────────────────────────────────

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


# ── Priority: Link SAME_AS ────────────────────────────────────────────────────

def handle_link_same_as(element_a_name: str, element_b_name: str) -> str:
    candidates_a = db.find_elements_by_name(element_a_name)
    candidates_b = db.find_elements_by_name(element_b_name)

    if not candidates_a:
        return f"❌ Could not find element **\"{element_a_name}\"**."
    if not candidates_b:
        return f"❌ Could not find element **\"{element_b_name}\"**."

    el_a = candidates_a[0]
    el_b = candidates_b[0]

    if el_a["id"] == el_b["id"]:
        return f"ℹ️ **\"{element_a_name}\"** and **\"{element_b_name}\"** resolved to the same record — no link needed."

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
    best = matches[0]
    sim = best.get("similarity", 0.0)
    if sim >= 0.90:
        return {"verdict": "use_existing", "match": best, "similarity": sim}
    elif sim >= 0.70:
        return {"verdict": "synonym", "match": best, "similarity": sim}
    return {"verdict": "new", "match": None, "similarity": sim}


# ── Step B: Scoped element reconciliation ──────────────────────────────────────

def reconcile_element_semantic(name: str, entity_type_id: int) -> dict:
    embedding = db.embed(name)
    matches = db.semantic_search_elements_in_entity(embedding, entity_type_id, threshold=0.70, count=5)
    if not matches:
        return {"verdict": "new", "match": None, "similarity": 0.0}
    best = matches[0]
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
        f'Field: "{field_name}"\nValue: {json.dumps(field_value)}'
    )
    result = _json_chat(FIELD_DESC_SYSTEM, user_msg)
    return result.get("description", f"The {field_name} of {element_name}.")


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


# ── Main orchestrator ──────────────────────────────────────────────────────────

def process_input(user_text: str, chat_history: Optional[list[dict]] = None) -> dict:
    """
    Main entry point called by app.py.

    chat_history: last N {"role","content"} turns from st.session_state.messages.
                  Used for pronoun resolution, "actually…" corrections, etc.

    Returns:
    {
      "actions":              list,
      "pending_confirmation": bool,
      "message":              str,
      "query_answer":         str | None,
      "mode":                 str,
    }
    """
    history = (chat_history or [])[-10:]  # Keep last 10 turns max

    light_ctx = _build_light_context()
    plan = parse_intent(user_text, light_ctx, history)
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

    for action in actions:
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
            name = action["name"]
            description = action.get("description", "")
            check = reconcile_entity_type_semantic(name, description)

            if check["verdict"] == "use_existing":
                existing = check["match"]
                entity_type_cache[name.lower()] = existing["id"]
                action["_used_existing"] = existing
                messages.append(
                    f"ℹ️ Using existing entity type **\"{existing['name']}\"** "
                    f"({check['similarity']:.0%} match)."
                )
            elif check["verdict"] == "synonym":
                existing = check["match"]
                result["pending_confirmation"] = True
                result["mode"] = "confirm"
                action["_reconcile"] = check
                messages.append(
                    f"🤔 Found similar category **\"{existing['name']}\"** ({check['similarity']:.0%}). "
                    f"Reply **'yes, use it'** or **'no, create new'**."
                )
            else:
                entity = db.create_entity_type(name, description)
                action["_created"] = entity
                entity_type_cache[name.lower()] = entity["id"]
                messages.append(f"✅ Created entity type **\"{name}\"**.\n> {description}")

        # ── Create Relationship Type ────────────────────────────────────────
        elif atype == "create_relationship_type":
            name = action["name"]
            from_id = entity_type_cache.get(action.get("from_entity_type", "").lower())
            to_id = entity_type_cache.get(action.get("to_entity_type", "").lower())
            if from_id is None or to_id is None:
                messages.append(
                    f"❌ Entity types **\"{action.get('from_entity_type')}\"** or "
                    f"**\"{action.get('to_entity_type')}\"** not found. Create them first."
                )
            else:
                rel = db.create_relationship_type(name, action["description"], from_id, to_id)
                action["_created"] = rel
                messages.append(
                    f"✅ Created relationship type **\"{name}\"** "
                    f"({action['from_entity_type']} → {action['to_entity_type']}).\n"
                    f"> {action['description']}"
                )

        # ── Create / Update Element — Step B ───────────────────────────────
        elif atype in ("create_element", "update_element"):
            entity_type_name = action.get("entity_type", "")
            entity_type_id = entity_type_cache.get(entity_type_name.lower())
            if entity_type_id is None:
                messages.append(f"❌ Entity type **\"{entity_type_name}\"** not found. Create it first.")
                continue

            element_name = action["name"]
            raw_fields = action.get("fields", {})
            check = reconcile_element_semantic(element_name, entity_type_id)

            if check["verdict"] == "update":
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
                        f"🔄 Updated **\"{matched_el['name']}\"** ({sim_pct} match).\n"
                        f"Added fields: {key_list}"
                    )
                else:
                    messages.append(
                        f"🔄 **\"{matched_el['name']}\"** ({sim_pct} match) already has all "
                        f"the provided fields. No changes needed."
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
                if check["match"]:
                    hint = (
                        f"\n💡 **\"{check['match']['name']}\"** is somewhat similar "
                        f"({check['similarity']:.0%}). Say **'merge {element_name}'** if same entity."
                    )
                messages.append(
                    f"✅ Created **\"{element_name}\"** (type: {entity_type_name}).\n"
                    + (f"Fields:\n{field_list}" if field_list else "")
                    + hint
                )

        # ── Create Element Relationship ─────────────────────────────────────
        elif atype == "create_element_relationship":
            all_elements = {e["name"].lower(): e["id"] for e in db.list_elements()}
            rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types()}
            from_id = all_elements.get(action.get("from_element", "").lower())
            to_id = all_elements.get(action.get("to_element", "").lower())
            rel_id = rel_map.get(action.get("relationship_type", "").lower())
            if from_id is None or to_id is None or rel_id is None:
                messages.append(
                    "❌ Could not resolve elements or relationship type. Ensure they all exist first."
                )
            else:
                rel = db.create_element_relationship(from_id, to_id, rel_id, action["description"])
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
