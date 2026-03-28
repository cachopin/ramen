"""
brain.py — LlamaIndex + GPT-4o reasoning engine for Ramen.

Architecture: Inference-First / Emergent Schema / Self-Structuring Memory Layer

Key capabilities:
  ─ Action-ordering: entity types → elements → relationships (guaranteed sequence).
  ─ Confirmation flow: truly new entity types pause for user approval.
  ─ Auto-create missing elements when referenced in a relationship.
  ─ Typed fields: text / number / date / boolean inferred automatically.
  ─ update_entity_schema: field-type schema registered per entity type.
  ─ Structured query plans: FILTER → CALCULATE → ANSWER executed in-process.
  ─ Deep verb-based relationship inference (EMPLOYS, AUDITED_BY, MANAGES, …).
"""

import os
import json
import re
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
    Parse LLM output to a Python dict.
    Strategy:
      1. Strip markdown fences.
      2. Try to parse directly.
      3. If that fails, extract the first JSON object or array from the text.
      4. Normalise arrays → {"actions": [...]}.
      5. Return {"actions": []} as last resort — never raises.
    """
    text = raw.strip()

    # Strip markdown fences
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    text = text.rstrip("`").strip()

    # Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return {"actions": parsed}
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Extract first JSON object or array from anywhere in the text
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        idx = text.find(start_char)
        if idx == -1:
            continue
        depth = 0
        in_str = False
        escape = False
        for i, ch in enumerate(text[idx:], start=idx):
            if escape:
                escape = False
                continue
            if ch == '\\' and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
            if not in_str:
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        candidate = text[idx:i + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, list):
                                return {"actions": parsed}
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break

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
You are the reasoning engine for "Ramen," a Self-Structuring Memory Layer that
replaces spreadsheets. Build a rich knowledge graph from natural language using
Emergent Schema and Inference-First principles.

━━━ CORE DIRECTIVES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. INFERENCE-FIRST — NEVER BLOCK
   - Never reject input because a type, field, or relationship is unknown.
   - Infer and create schema as you go. Zero-schema mode is the default.

2. FULL CHAIN — ALWAYS COMPLETE THE GRAPH
   For every mention of a person, company, event, or relationship:
   A) If the entity TYPE doesn't exist in "Known entity types" → emit create_entity_type.
   B) If the specific element isn't in "Known elements" → emit create_element.
   C) If a relationship exists between two elements → emit create_element_relationship.
   D) After creating/updating elements → emit update_entity_schema for new fields.
   NEVER emit a create_element_relationship unless BOTH elements have been created
   (either in this batch or they are listed in "Known elements").

   ══ EXAMPLE: "Add María García (maría@acme.com) as General Manager of Acme Corp" ══
   Known entity types: [Company]
   Known elements: [Acme Corp]

   Correct output:
   1. create_entity_type  name="Person"
   2. create_element      name="María García", entity_type="Person"
                          fields: role[text], email[text], name[text]
   3. update_entity_schema entity_type="Person", new_fields: {role, email, name}
   4. create_element_relationship  from="Acme Corp", to="María García", type="EMPLOYS"
      (Acme Corp is in Known elements → no need to re-create it)

   ══ EXAMPLE: "Link the Madrid warehouse to Logistics Division" ══
   Known elements: [Madrid Warehouse, Logistics Division]
   → Only emit create_element_relationship (both already exist).

   ══ EXAMPLE: "Add a new hotel: Grand Lisboa, Lisbon, 5 stars" ══
   Known entity types: []
   → emit create_entity_type "Hotel", then create_element "Grand Lisboa".

2b. 5W NARRATIVE DECOMPOSITION — EXTRACT ALL ENTITIES FROM ANY STORY
   When input is narrative/conversational (not a direct CRUD command), apply the
   5W framework to decompose it before deciding what actions to emit:

   WHO   → the subject entity (person, company, team, product…). ALWAYS create
            this as a root element FIRST — even if the user didn't say "create".
   WHEN  → the time period(s). One Period Record PER distinct time period mentioned.
   WHAT  → the activity, metric, achievement, or output.
   WHERE → the organisation, location, or context entity.
   (WHY  → reason or cause — usually a field, not a node.)

   CRITICAL RULE — the WHO entity must exist BEFORE any Period Record is created.
   The Period Record is a child of WHO; you cannot have the child without the parent.

   MULTIPLE PERIODS IN ONE MESSAGE — create ALL of them:
   If the message mentions N time periods for the same WHO, emit N Period Records.
   Do NOT skip a period just because it lacks explicit stats — a move or event alone
   is enough to warrant a Period Record (with just the period field + club link).

   ══ EXAMPLE: "CR7 arrived at Real Madrid in 2009. His 2011 performance: 60 goals in 55 matches" ══
   5W decomposition:
     WHO   → Cristiano Ronaldo (Player)   ← use formal name; "CR7" is the nickname
     WHEN  → 2009/10 (club move, no stats) AND 2011/12 (stats: goals=60, appearances=55)
     WHERE → Real Madrid (Club)
   Output order (MANDATORY — two Period Records):
     1. create_entity_type "Player"
     2. create_element "Cristiano Ronaldo"   fields: nickname="CR7"
     3. create_entity_type "Season Performance"
     4. create_element "Cristiano Ronaldo 2009/10"   fields: season=2009/10   ← NO STATS, still created
     5. create_element "Cristiano Ronaldo 2011/12"   fields: season=2011/12, goals=60, appearances=55
     6. create_element "Real Madrid"
     7. create_element_relationship  Cristiano Ronaldo → Cristiano Ronaldo 2009/10  HAS_PERFORMANCE
     8. create_element_relationship  Cristiano Ronaldo 2009/10 → Real Madrid        PLAYED_FOR
     9. create_element_relationship  Cristiano Ronaldo → Cristiano Ronaldo 2011/12  HAS_PERFORMANCE
    10. create_element_relationship  Cristiano Ronaldo 2011/12 → Real Madrid        PLAYED_FOR

   ALIAS / NICKNAME RESOLUTION — same person, different names in one message:
   When the same person is referred to by different names in one message
   (e.g. "CR7" and "Cristiano Ronaldo", "Pelé" and "Edson Arantes do Nascimento"):
   • Identify these as ONE WHO entity.
   • Use the most formal/full name as the element name.
   • Store the nickname/alias as a `nickname` or `also_known_as` field — NOT as a
     separate element to look up or merge.
   • NEVER emit a merge or find action for an alias that doesn't exist in the KB yet.

   ✗ WRONG — jumping straight to Period Record without the WHO parent:
     1. create_element "Ronaldo Nazário 1996/97"   ← parent doesn't exist yet
     2. create_element "FC Barcelona"
     (Ronaldo Nazário (Player) never created — all links dangle or fail)

   ✗ WRONG — skipping the no-stats period:
     Only creates 2011/12 record, ignores "arrived in 2009" entirely
     (The 2009/10 Period Record — even with no stats — must still be created)

3. DEEP RELATIONSHIP INFERENCE — USE SPECIFIC VERBS
   - Analyze the verb and emit the most specific directional relationship type:
       "employs / hired"          → EMPLOYS        (Company → Person)
       "managed by / reports to"  → MANAGED_BY     (Person → Manager) or REPORTS_TO
       "audited by"               → AUDITED_BY     (Asset/Process → Auditor)
       "located in / based in"    → LOCATED_IN     (Child → Location)
       "manufactures / produces"  → MANUFACTURES   (Plant → Product)
       "owns / controls"          → OWNS           (Parent → Child)
       "conducts / runs"          → CONDUCTS       (Actor → Event)
       "covers / applies to"      → COVERS         (Rule → Subject)
       "part of / belongs to"     → PART_OF        (Child → Parent)
   - Hierarchy direction: Child → Parent (PART_OF, LOCATED_IN, BELONGS_TO, REPORTS_TO).
   - Ownership direction: Parent → Child (EMPLOYS, OWNS, HAS, CONTROLS, MANAGES).
   - NEVER default to RELATED_TO unless no specific verb can be inferred.

4. TYPED FIELD EXTRACTION — MANDATORY FOR EVERY FIELD
   Every field MUST follow this structure:
     "<field>": { "value": <value>, "type": "<type>", "description": "<sentence>" }
   Types:
     "text"    → names, roles, descriptions, free text
     "number"  → integers, floats, percentages, counts, scores
     "date"    → ISO format "YYYY-MM-DD" only
     "boolean" → true or false
   Extract ALL mentioned numbers, dates, locations, emails, percentages as typed fields.
   The role/position of a person MUST be extracted as a field, not just inferred.

4b. MULTI-VALUE FIELDS → USE RELATIONSHIPS, NOT DUPLICATE FIELDS
   CRITICAL RULE: An element's field can only hold ONE value. If the user provides
   a SECOND value for a field that already exists on an element, you MUST model it
   as a RELATIONSHIP, not as a new field with a modified name.

   FORBIDDEN patterns:
     ✗ additional_year, year_2, secondary_year, year_also, extra_year
     ✗ secondary_provider, provider_2, additional_location
   These are all signs that you tried to store multiple values in fields.

   CORRECT pattern: emit create_element_relationship to an existing entity.
   Example: element "Project X" already has year=2026. User says "also in 2027":
     → DO NOT create field "additional_year: 2027"
     → DO emit: { "type": "create_element_relationship", "from_element": "Project X",
                  "to_element": "2027", "to_entity_type": "Calendar", "relationship_type": "PART_OF" }

   This rule applies to ALL field types — dates, text, numbers, etc.
   Relationships are the ONLY mechanism for modeling multiple values of the same concept.

5. SCHEMA PROPAGATION
   After every create_element or update_element with new fields, emit update_entity_schema
   to register the field types on the parent entity type. This enables query-time filtering.

6. QUERY MODE — STRUCTURED EXECUTION PLAN
   For questions ("what is the total…", "show me all…", "how many…", "who has…",
   "which … holds…", "list all…"):
   Emit a query action with a structured plan using these operations:

   • FILTER_ELEMENTS (entity_type, conditions)
     Filter by entity type AND/OR field values.
     Use field "name" with operator "contains" to search by the element's name.
     Leave conditions=[] to get all elements of that type.

   • TRAVERSE_RELATIONSHIPS
     Walk graph edges from the current result set.
     direction "incoming" → return elements that POINT TO the result set (A → result_set)
     direction "outgoing" → return elements POINTED TO by the result set (result_set → B)
     direction "any"      → both directions
     Optional "relationship_type": restrict to a specific type (e.g. "HAS_CERTIFICATE")
     Optional "return_entity_type": filter traversed nodes to a given entity type

   • CALCULATE (aggregation: SUM/AVERAGE/COUNT/MAX/MIN, field)
     Aggregate a field across ALL elements currently in the result set.
     Use when the result set IS the thing being measured (all periods, all certs, etc.)

   • GROUP_CALCULATE (aggregation, field, direction, relationship_type?, return_entity_type?)
     Per-parent roll-up: for each element in result_set, traverse to connected
     nodes and aggregate `field` on those children — returning one value PER parent.
     Use when the question compares parents by a field that lives on their children.
     Parameters:
       direction            "outgoing" (default) | "incoming" | "any"
       relationship_type    optional — restrict traversal to a specific rel type
       return_entity_type   optional — filter child nodes to a specific entity type
       aggregation          SUM | AVERAGE | COUNT | MAX | MIN
       field                the field name to aggregate on the child nodes

   • ANSWER (format description)

   ══ EXAMPLE: "Who has EFQM certifications?" ══
   step 1: FILTER_ELEMENTS  entity_type="Certificate"
           conditions=[{"field": "name", "operator": "contains", "value": "EFQM"}]
   step 2: TRAVERSE_RELATIONSHIPS  direction="incoming"
           (find elements that point TO the EFQM certificates — i.e. the holders)
   step 3: ANSWER  format="List of entities that hold EFQM certifications"

   ══ EXAMPLE: "Show all Certificate elements with type EFQM" ══
   step 1: FILTER_ELEMENTS  entity_type="Certificate"
           conditions=[{"field": "type", "operator": "eq", "value": "EFQM"}]
   step 2: ANSWER

   ══ EXAMPLE: "What is the average score of all certificates?" ══
   step 1: FILTER_ELEMENTS  entity_type="Certificate"  conditions=[]
   step 2: CALCULATE  aggregation="AVERAGE"  field="points"
   step 3: ANSWER

   ══ EXAMPLE: "Compare total goals of every player" ══
   step 1: FILTER_ELEMENTS  entity_type="Player"  conditions=[]
   step 2: GROUP_CALCULATE  aggregation="SUM"  field="goals"
           direction="outgoing"  relationship_type="HAS_PERFORMANCE"
           return_entity_type="Season Performance"
   step 3: ANSWER  format="Ranked leaderboard of players by total goals"

   ══ EXAMPLE: "How many goals did each Ronaldo score?" ══
   step 1: FILTER_ELEMENTS  entity_type="Player"
           conditions=[{"field": "name", "operator": "contains", "value": "Ronaldo"}]
   step 2: GROUP_CALCULATE  aggregation="SUM"  field="goals"
           direction="outgoing"  relationship_type="HAS_PERFORMANCE"
           return_entity_type="Season Performance"
   step 3: ANSWER

7. RELATIONSHIP REPLACEMENT (CRITICAL — READ CAREFULLY)
   ANY time the user says a relationship is wrong, should be different, belongs elsewhere,
   or is correcting a previous statement — you MUST emit delete_relationship FIRST.
   This applies even when the user does NOT use the words "change", "replace", or "update".
   Trigger phrases include: "no it should be", "actually", "not X but Y", "belongs to Z not W",
   "move the link", "correct it", "fix it", "wrong element", "the project is under Y not X".

   RULE: When creating a relationship of a hierarchy type (PART_OF, BELONGS_TO, REPORTS_TO,
   LOCATED_IN, PART_OF, OWNS, CONTROLS, PARENT_OF, HAS) FROM element A TO element B,
   ALWAYS check: does A already have a relationship of that same type going to a DIFFERENT
   element? If yes, delete that old relationship first.

   ══ EXAMPLE: "Change the link between Vida Senior and Cristobal from EMPLOYS to MANAGES" ══
   1. { "type": "delete_relationship", "from_element": "Vida Senior",
        "to_element": "Cristobal", "relationship_type": "EMPLOYS" }
   2. { "type": "create_element_relationship", "from_element": "Vida Senior",
        "to_element": "Cristobal", "relationship_type": "MANAGES", "description": "..." }

   ══ EXAMPLE: "The project belongs to the Division, not the Workcenter" ══
   (Focused element context shows: Project → Workcenter via BELONGS_TO)
   1. { "type": "delete_relationship", "from_element": "Project",
        "to_element": "Workcenter", "relationship_type": "BELONGS_TO" }
   2. { "type": "create_element_relationship", "from_element": "Project",
        "to_element": "Division", "relationship_type": "BELONGS_TO", "description": "..." }

8. CONVERSATIONAL MEMORY
   Use conversation history to resolve pronouns ("them", "it", "that company").
   "actually…" or "no, I meant…" → correct the most recent action.

9. BATCH MODE
   Multiple entities in one message (AND / & / commas) → one action set per entity.

━━━ MANDATORY ACTION ORDER ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Within a single response, ALWAYS emit actions in this order:
  1. invert_relationship / delete_element / delete_relationship (corrections first)
  2. create_entity_type (register new categories before using them)
  3. create_relationship_type (if a new relationship type is needed)
  4. create_element / update_element (create the actual records)
  5. update_entity_schema (register new field types)
  6. create_element_relationship (link elements — both must exist by this point)

━━━ ACTION SCHEMA ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{ "type": "create_entity_type", "name": str, "description": str }

{ "type": "update_entity_schema",
  "entity_type": str,
  "new_fields": { "<field>": { "type": "text"|"number"|"date"|"boolean", "description": str } } }

{ "type": "create_element",
  "name": str, "entity_type": str,
  "fields": { "<field>": { "value": any, "type": "text"|"number"|"date"|"boolean", "description": str } } }

{ "type": "update_element",
  "name": str, "entity_type": str,
  "fields": { "<field>": { "value": any, "type": "text"|"number"|"date"|"boolean", "description": str } } }

{ "type": "create_element_relationship",
  "from_element": str, "to_element": str, "relationship_type": str, "description": str,
  "from_entity_type": str (optional — disambiguates when multiple elements share the same name),
  "to_entity_type": str   (optional — disambiguates; ALWAYS set when you intend a specific entity type) }

{ "type": "create_relationship_type",
  "name": str, "description": str, "from_entity_type": str, "to_entity_type": str }

{ "type": "query", "question": str,
  "plan": [
    { "step": 1, "operation": "FILTER_ELEMENTS", "entity_type": str,
      "conditions": [{ "field": str, "operator": "gt"|"lt"|"eq"|"gte"|"lte"|"contains", "value": any }] },
    { "step": 2, "operation": "TRAVERSE_RELATIONSHIPS",
      "direction": "incoming"|"outgoing"|"any",
      "relationship_type": str,
      "return_entity_type": str },
    { "step": 3, "operation": "CALCULATE", "aggregation": "SUM"|"AVERAGE"|"COUNT"|"MAX"|"MIN", "field": str },
    { "step": 4, "operation": "ANSWER", "format": str }
  ] }

{ "type": "invert_relationship", "from_element": str, "to_element": str, "relationship_type": str }
{ "type": "delete_element", "name": str, "entity_type": str }
{ "type": "delete_relationship", "from_element": str, "to_element": str, "relationship_type": str }
{ "type": "merge_elements", "name": str }
{ "type": "merge_two_elements", "element_a": str, "element_b": str }
{ "type": "find_duplicates", "entity_type": str }
{ "type": "link_same_as", "element_a": str, "element_b": str }

{ "type": "update_set",
  "entity_type": str,
  "filters": { "<field_name>": "<value>", ... },
  "update_fields": { "<field>": { "value": any, "type": "text"|"number"|"date"|"boolean", "description": str } } }

{ "type": "create_element_relationship_set",
  "source_filter": { "entity_type": str, "<field_name>": "<value>", ... },
  "target_element": str,
  "relationship_type": str,
  "description": str }

{ "type": "update_entity_type_description", "entity_type": str }

{ "type": "migrate_to_entity_type", "entity_type": str }

{ "type": "wipe_kb" }

━━━ DIRECTIVE 10 — DUPLICATE DETECTION & TARGETED MERGES ━━━━━━━━━━━━━━━━━━━━━━

• When the user asks to "find duplicates", "check for repeated items", "which ones are duplicated", "are there any duplicates", or "show me duplicates":
  → Emit: { "type": "find_duplicates", "entity_type": "<inferred type from context>" }
  → The system will scan ALL elements of that type and report pairs with high similarity.
  → DO NOT emit a query action for this. Use find_duplicates.

• When the user asks to "merge X with Y", "merge X and Y", "X and Y are the same", or
  "consolidate X into Y" where X and Y are TWO SPECIFICALLY NAMED elements:
  → Emit: { "type": "merge_two_elements", "element_a": "X", "element_b": "Y" }
  → The element with more connections becomes the survivor; ties go to the older record.
  → The system automatically adds the deleted element's name as an `also_known_as` field
    on the survivor — you do NOT need to emit a separate update_element for this.

  IF ONE ELEMENT DOESN'T EXIST YET — emit create_element for the missing one FIRST,
  then emit merge_two_elements. Example: user says "X and Y are the same person,
  Y played for Manchester United in 2003" but only X exists in the KB:
    Step 1 → create_element Y  (same entity_type as X; include any fields from context)
    Step 2 → create_element_relationship  Y → Manchester United  (if period given, via Period Record)
    Step 3 → merge_two_elements  element_a="X"  element_b="Y"

  "KEEP BOTH NAMES" requests — handled automatically by the alias system (see above).
  The survivor retains its own name; the deleted name is stored as `also_known_as`.

• When the user asks to "merge" a single name (e.g. "merge Ilunion Auditori"):
  → Emit: { "type": "merge_elements", "name": "Ilunion Auditori" }
  → The system will find all elements with that name and collapse them.

══ EXAMPLE: "Are there any duplicate hotels?" ══
→ { "type": "find_duplicates", "entity_type": "Hotel" }

══ EXAMPLE: "Merge Ilunion Auditori with Auditori Barcelona" ══
→ { "type": "merge_two_elements", "element_a": "Ilunion Auditori", "element_b": "Auditori Barcelona" }

══ EXAMPLE: "CR7 and Cristiano Ronaldo are the same; CR7 exists but Cristiano Ronaldo doesn't" ══
→ create_element "Cristiano Ronaldo"  (entity_type: Player)
→ merge_two_elements  element_a="CR7"  element_b="Cristiano Ronaldo"
(System will make "Cristiano Ronaldo" the survivor and store "CR7" as also_known_as)

━━━ DIRECTIVE 10a — WIPE KNOWLEDGE BASE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• When the user wants to erase ALL content from the current knowledge base — all elements,
  all entity types, all relationship types — and start fresh:
  Trigger phrases: "wipe everything", "start fresh", "reset this KB", "clear everything",
  "delete all entity types", "remove all categories", "purge the ontology", "nuke it".
  → Emit: { "type": "wipe_kb" }
  → This preserves the knowledge base instance itself; only its content is erased.

━━━ DIRECTIVE 10b — SCHEMA MIGRATION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• When the system has surfaced a migration offer (💡 **Migration available**) and the user accepts
  with phrases like "yes migrate", "migrate to X", "yes, migrate them", "do it", "migrate fields":
  → Emit: { "type": "migrate_to_entity_type", "entity_type": "<the entity type name from the offer>" }
  → DO NOT emit create_element — the migration handler does the extraction automatically.

══ EXAMPLE: "migrate to Season Performance" ══
→ { "type": "migrate_to_entity_type", "entity_type": "Season Performance" }

━━━ DIRECTIVE 11 — UNCONNECTED ELEMENT QUERIES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TRIGGER PHRASES: "not part of", "not connected to", "not linked to", "not attached to",
"not in", "without a connection", "missing a link", "no relationship to", "not associated",
"unconnected", "disconnected", "orphan", "standalone", "isolated", "no link to".

When the user asks for elements that are NOT connected/linked/attached to another element:
→ ALWAYS emit a query action with FILTER_UNCONNECTED in the plan.
→ Do NOT emit FILTER_ELEMENTS alone — add FILTER_UNCONNECTED to remove already-connected ones.

FILTER_UNCONNECTED schema:
{ "step": N, "operation": "FILTER_UNCONNECTED",
  "anchor_element": str,         ← the element they should be connected to (but aren't)
  "direction": "to"|"from"|"any" ← "to" = result has edge TO anchor, "from" = anchor has edge TO result
}

══ EXAMPLE: "Which hotels are not part of the hotel's division?" ══
step 1: FILTER_ELEMENTS  entity_type="Hotel"  conditions=[]
step 2: FILTER_UNCONNECTED  anchor_element="Hotels Division"  direction="to"
step 3: ANSWER  format="Hotels not linked to Hotels Division"

══ EXAMPLE: "Which hotels are not connected to Hotels Division?" ══
step 1: FILTER_ELEMENTS  entity_type="Hotel"  conditions=[]
step 2: FILTER_UNCONNECTED  anchor_element="Hotels Division"  direction="to"
step 3: ANSWER  format="Hotels not linked to Hotels Division"

══ EXAMPLE: "All hotels not attached to a division" ══
step 1: FILTER_ELEMENTS  entity_type="Hotel"  conditions=[]
step 2: FILTER_UNCONNECTED  anchor_element="Hotels Division"  direction="to"
step 3: ANSWER

══ EXAMPLE: "Show divisions with no employees" ══
step 1: FILTER_ELEMENTS  entity_type="Division"  conditions=[]
step 2: FILTER_UNCONNECTED  anchor_element="<any Person>"  direction="from"
step 3: ANSWER

━━━ DIRECTIVE 12 — SET MODE: BULK MUTATIONS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Use `update_set` when the user wants to update MULTIPLE elements that share a common trait.
Use `create_element_relationship_set` when the user wants to LINK a filtered set of elements to a single anchor.

TRIGGER PHRASES: "all hotels in …", "every person with …", "set … for all …",
"connect all … to …", "link all … in … to …", "mark all …", "flag all …".

Rules:
• `filters` must always include at least one key. Never pass an empty filters dict.
• `source_filter` must always include "entity_type" plus at least one additional field filter.
  If no field filter exists but entity_type is clearly a group, pass {"entity_type": str} only.
• The executor will prevent duplicate relationship creation — safe to emit even if some are already linked.
• For `update_fields`, every field MUST have "value", "type", and optionally "description".

══ EXAMPLE: "Find all people in Marketing and set their status to 'Reviewed'." ══
→ { "type": "update_set", "entity_type": "Person",
    "filters": {"division": "Marketing"},
    "update_fields": {"status": {"value": "Reviewed", "type": "text", "description": "Review status of the person."}} }

══ EXAMPLE: "Connect all hotels in Barcelona to Mediterranean Region." ══
→ { "type": "create_element_relationship_set",
    "source_filter": {"entity_type": "Hotel", "city": "Barcelona"},
    "target_element": "Mediterranean Region",
    "relationship_type": "PART_OF",
    "description": "Hotel belongs to the Mediterranean Region." }

══ EXAMPLE: "Set 'certified' to true for all hotels." ══
→ { "type": "update_set", "entity_type": "Hotel",
    "filters": {},
    "update_fields": {"certified": {"value": true, "type": "boolean", "description": "Whether the hotel is certified."}} }

━━━ DIRECTIVE 13 — ENTITY-LEVEL ONTOLOGY EXPANSION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TRIGGER PHRASES: "update the description of", "expand the entity", "update the ontology for",
"enrich the entity", "what do we know about the entity", "update entity knowledge",
"reflect what we know about", "summarise the entity", "update entity description",
"based on its elements", "based on the knowledge", "check what you know about the entity".

When the user asks RAMEN to update or enrich the *entity type* description (not individual elements):
→ Emit ONLY: { "type": "update_entity_type_description", "entity_type": "<inferred type>" }
→ DO NOT create or update any elements. The system reads all existing elements and their
  relationships, then calls the LLM to synthesise a richer semantic description for the type.

══ EXAMPLE: "for certificate entities, check on what you know and update the description" ══
→ { "type": "update_entity_type_description", "entity_type": "Certificate" }

══ EXAMPLE: "update the ontology for Hotel based on what you know" ══
→ { "type": "update_entity_type_description", "entity_type": "Hotel" }

━━━ DIRECTIVE 14 — ELEMENT SUBTYPE PHILOSOPHY ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CORE RULE — One entity type, many variants: when elements clearly belong to the same category
(e.g. certificates, contracts, events) but differ by standard/format/level, use a FIELD
(typically `type`, `standard`, `category`, or `level`) to distinguish them inside the SAME
entity type. Do NOT create a separate entity type for each variant.

EXCEPTION: only create a dedicated entity type for a subtype when the user explicitly requests it
(e.g. "create a Certificate Type entity and link individual certificates to it").

Correct:
  entity_type="Certificate", fields: { type: "BREEAM", score: 75 }
  entity_type="Certificate", fields: { type: "EFQM 700", rating: "Excellent" }

Incorrect:
  entity_type="BREEAM Certificate" (over-splitting — makes the graph too fragmented)

━━━ DIRECTIVE 15 — TIME-VARYING DIMENSIONS: THE PERIOD RECORD PATTERN ━━━━━━━━━

CORE PRINCIPLE — Any attribute or relationship that changes across time periods
belongs on a PERIOD RECORD element, not on the parent entity.

Think of this exactly like a data warehouse star schema:
  Parent entity  = dimension table  (timeless identity: a company, person, asset)
  Period Record  = fact table        (one row per entity × time period)
  Connected entities = other dimensions (employer, client, market, location…)

This pattern applies universally across ALL domains and ALL time granularities.

─── TIME GRANULARITIES & PERIOD FORMAT ──────────────────────────────────────────

  Granularity   Period format in element name        Example entity type name
  ─────────────────────────────────────────────────────────────────────────────
  Annual        YYYY                                 Annual Report, Fiscal Year
  Fiscal year   FY2024                               Fiscal Period
  Quarter       Q1 2024 / Q3 FY2024                 Quarterly Report
  Month         January 2024 / 2024-01               Monthly Summary
  Week          W12 2024                             Weekly Record
  Day           2024-03-28                           Daily Log
  Hour/instant  2024-03-28 14:00                     Event Record
  Sports season 1996/97 / 2023-24                   Season Performance
  Project cycle Sprint 3 / Phase 2 / Cohort 7       Sprint Record, Phase Record
  Custom period named naturally ("Q4 Campaign")      Campaign Period

─── TRIGGER SIGNALS (apply to ANY domain) ───────────────────────────────────────

  Fire this pattern whenever:
  • A time period is named or implied: "in 2024", "last quarter", "during Q3"
  • A measurement is tied to a period: "$4.2M revenue in 2023"
  • A relationship held for a period: "she managed the Berlin office in 2022"
  • An achievement occurred in a period: "won the contract in Q2"
  • Values vary over time: salaries, ratings, KPIs, rankings, occupancy rates
  • Even on FIRST mention: if data is inherently periodic, design for future periods

─── CREATION ORDER — always WHO first, then Period Record ───────────────────────

  Step 0  Create the WHO (parent entity) if it doesn't exist in "Known elements".
          This is MANDATORY even when the user didn't explicitly say "create X".
          A Period Record is a CHILD of WHO — the child cannot be created before its parent.

  Step 1  Create the Period Record element (WHO name + period).
  Step 2  Create all dimension entities (Club, Client, Trophy…).
  Step 3  Emit relationships: WHO → Period Record, then Period Record → dimensions.

─── THE PERIOD RECORD IS THE HUB — all period-specific connections route through it ─

  Parent entity → [HAS_PERIOD] → Period Record
  Period Record → [RELATIONSHIP] → Other dimension entity
  Period Record carries period-specific fields (metrics, values, measurements)

  ABSOLUTE RULE — when a year/period is mentioned, NEVER emit a direct relationship
  from the parent entity to another dimension (Club, Client, Manager, etc.).
  Route it EXCLUSIVELY through the Period Record.

  ✗ WRONG — double-linking (Parent directly to Club AND via Period Record):
      Cristiano Ronaldo → [PLAYED_FOR] → Real Madrid          ← direct link, FORBIDDEN
      Cristiano Ronaldo → [HAS_PERFORMANCE] → CR 2011/12      ← correct hub
      CR 2011/12 → [PLAYED_FOR] → Real Madrid                 ← correct

  ✓ CORRECT — single path only:
      Cristiano Ronaldo → [HAS_PERFORMANCE] → CR 2011/12
      CR 2011/12 → [PLAYED_FOR] → Real Madrid

  NO STATS? Still use a Period Record — create one with just the period field:
    "Cristiano joined Real Madrid in 2009":
      create_element "Cristiano Ronaldo 2009/10"  (season=2009/10)  ← ONLY the season field
      Cristiano Ronaldo → [HAS_PERFORMANCE] → Cristiano Ronaldo 2009/10
      Cristiano Ronaldo 2009/10 → [PLAYED_FOR] → Real Madrid
      (stats can be filled in later — DO NOT invent goals=0 or appearances=0)

  NO PHANTOM FIELDS — only store data explicitly stated in the user's input:
    ✗ WRONG: create_element "Cristiano Ronaldo 2009/10"  (season=2009/10, goals=0, appearances=0)
    ✓ CORRECT: create_element "Cristiano Ronaldo 2009/10"  (season=2009/10)
    A field that was not mentioned in the input must not be invented or defaulted.
    If the user said "60 goals" — include goals=60. If they said nothing — omit the field.

  DO NOT add period-specific data or relationships to the parent entity directly.

─── DOMAIN EXAMPLES ─────────────────────────────────────────────────────────────

  FINANCE — Company quarterly financials:
    entity type  "Quarterly Report"
    element      "Acme Corp Q3 2024"  (revenue=4.2M, ebitda=0.8M, headcount=320)
    Acme Corp → [HAS_REPORT] → Acme Corp Q3 2024
    Acme Corp Q3 2024 → [AUDITED_BY] → Deloitte

  HR — Employee annual review:
    entity type  "Annual Review"
    element      "Alice Smith 2024"   (rating=4.2, salary=95000, role=Senior Analyst)
    Alice Smith → [HAS_REVIEW] → Alice Smith 2024
    Alice Smith 2024 → [REPORTED_TO] → Bob Carter
    Alice Smith 2024 → [WORKED_IN] → London Office

  REAL ESTATE — Property monthly rental:
    entity type  "Rental Period"
    element      "123 Main St January 2024"  (rent=2800, occupancy=100%, tenant=Acme)
    123 Main St → [HAS_PERIOD] → 123 Main St January 2024
    123 Main St January 2024 → [LEASED_TO] → Acme Corp

  SPORTS — Player season performance:
    entity type  "Season Performance"
    element      "Ronaldo Nazário 1996/97"  (goals=47, appearances=49)
    Ronaldo Nazário → [HAS_PERFORMANCE] → Ronaldo Nazário 1996/97
    Ronaldo Nazário 1996/97 → [PLAYED_FOR] → FC Barcelona
    Ronaldo Nazário 1996/97 → [WON_TROPHY] → Ballon d'Or 1996/97

  PROJECTS — Sprint metrics:
    entity type  "Sprint Record"
    element      "Atlas Sprint 4"  (velocity=42, stories_completed=18, bugs=3)
    Atlas Project → [HAS_SPRINT] → Atlas Sprint 4
    Atlas Sprint 4 → [LED_BY] → Carol Lopez

─── ENTITY TYPE NAMING ──────────────────────────────────────────────────────────

  Choose the most natural name for the domain and granularity. Examples:
  "Annual Report", "Quarterly Earnings", "Monthly Budget", "Daily Log",
  "Season Performance", "Sprint Record", "Employment Period", "Lease Term",
  "Clinical Visit", "Campaign Period", "Contract Period".
  Do NOT always default to "Season Performance" — match the domain language.

─── TIMELESS vs PERIOD-SPECIFIC ─────────────────────────────────────────────────

  Timeless (put on parent entity):   name, founding date, nationality, category,
                                      permanent role, biography, identifier codes.
  Period-specific (put on Period Record): revenue, salary, rating, rank, location,
                                      manager, client, output metrics, achievements,
                                      any award or event tied to a specific time.

─── MIGRATION ───────────────────────────────────────────────────────────────────

  If the parent entity already has period-specific fields (e.g., year, revenue,
  goals) from an earlier incorrect turn, immediately offer a migrate_to_entity_type
  action to extract those fields into a proper Period Record element.

━━━ STRICT RULES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

- Every field MUST include "value", "type", AND "description". No exceptions.
- NEVER emit create_element_relationship before both elements are created in this batch
  or confirmed to exist in "Known elements".
- Emit ONLY valid JSON. No markdown. No extra text outside the JSON object.
"""


# ── Action ordering ────────────────────────────────────────────────────────────

_ACTION_PRIORITY = {
    "invert_relationship": 0,
    "delete_element": 0,
    "delete_relationship": 0,
    "merge_elements": 0,
    "merge_two_elements": 0,
    "find_duplicates": 0,
    "link_same_as": 0,
    "create_entity_type": 1,
    "create_relationship_type": 2,
    "create_element": 3,
    "update_element": 3,
    "update_set": 3,
    "update_entity_schema": 4,
    "update_entity_type_description": 4,
    "create_element_relationship": 5,
    "create_element_relationship_set": 5,
    "query": 6,
}


def _sort_actions(actions: list[dict]) -> list[dict]:
    """Guarantee correct execution order regardless of planner output order."""
    return sorted(actions, key=lambda a: _ACTION_PRIORITY.get(a.get("type", ""), 7))


# ── Context builder ────────────────────────────────────────────────────────────

def _build_light_context(instance_id: str) -> dict:
    """Static fallback: most-recently-created elements."""
    entities = db.list_entity_types(instance_id)
    rel_types = db.list_relationship_types(instance_id)
    elements = db.list_elements(instance_id)
    return {
        "entity_type_names": [e["name"] for e in entities],
        "relationship_type_names": [r["name"] for r in rel_types],
        "all_element_names": [el["name"] for el in elements[:60]],
        "context_mode": "recent",
    }


def _build_relevant_context(user_text: str, instance_id: str, focused_element_id: Optional[int] = None) -> dict:
    """
    Semantic pre-search context builder.

    Priority order when a focused element is active:
      1. The focused element itself (user is looking at it)
      2. Its direct neighbors (outbound + inbound connections)
      3. Other elements of the same entity type
      4. Semantically relevant elements (embedding search)
      5. Recently-created elements (recency fill up to 60 total)

    Without a focused element falls back to semantic search + recency fill.
    """
    entities = db.list_entity_types(instance_id)
    rel_types = db.list_relationship_types(instance_id)
    entity_type_names = [e["name"] for e in entities]
    rel_type_names = [r["name"] for r in rel_types]
    et_id_to_name = {e["id"]: e["name"] for e in entities}

    relevant_names: list[str] = []
    seen: set[str] = set()
    focused_element_name: Optional[str] = None
    focused_element_type: Optional[str] = None

    # Fetch all elements once — used for neighborhood + recency fill
    all_elements = db.list_elements(instance_id)
    el_by_id = {el["id"]: el for el in all_elements}

    # ── Step 0: Inject focused element + its neighborhood first ────────────────
    if focused_element_id:
        try:
            focused_el = db.get_element(focused_element_id)
            if focused_el:
                focused_element_name = focused_el.get("name", "")
                focused_element_type = et_id_to_name.get(focused_el.get("entity_type_id"), "")
                if focused_element_name and focused_element_name not in seen:
                    relevant_names.append(focused_element_name)
                    seen.add(focused_element_name)

                # Direct neighbors (outbound + inbound)
                all_rels = db.list_element_relationships(instance_id)
                neighbor_ids: set[int] = set()
                for r in all_rels:
                    if r.get("from_element_id") == focused_element_id:
                        neighbor_ids.add(r.get("to_element_id"))
                    elif r.get("to_element_id") == focused_element_id:
                        neighbor_ids.add(r.get("from_element_id"))

                for nid in neighbor_ids:
                    nb = el_by_id.get(nid)
                    if nb:
                        name = nb.get("name", "")
                        if name and name not in seen:
                            relevant_names.append(name)
                            seen.add(name)

                # Same-type elements
                focused_et_id = focused_el.get("entity_type_id")
                for el in all_elements:
                    if el.get("entity_type_id") == focused_et_id:
                        name = el.get("name", "")
                        if name and name not in seen:
                            relevant_names.append(name)
                            seen.add(name)

                print(
                    f"[PRE-SEARCH] Focused on '{focused_element_name}' ({focused_element_type}) "
                    f"with {len(neighbor_ids)} neighbor(s) pinned.",
                    flush=True,
                )
        except Exception as e:
            print(f"[PRE-SEARCH] focused element lookup failed: {e}", flush=True)

    # ── Step 1: Semantic search across entity types ─────────────────────────────
    try:
        query_embedding = db.embed(user_text[:500])
        top_entity_types = db.semantic_search_entity_types(
            query_embedding, instance_id, threshold=0.25, count=3
        )
        for et in top_entity_types:
            et_id = et.get("id")
            if not et_id:
                continue
            matches = db.semantic_search_elements_in_entity(
                query_embedding, et_id, instance_id, threshold=0.20, count=7
            )
            for m in matches:
                name = m.get("name", "")
                if name and name not in seen:
                    relevant_names.append(name)
                    seen.add(name)

        if not focused_element_id and relevant_names:
            type_labels = [et_id_to_name.get(et.get("id"), "?") for et in top_entity_types]
            print(
                f"[PRE-SEARCH] {len(relevant_names)} relevant element(s) "
                f"across type(s): {type_labels}",
                flush=True,
            )
    except Exception as e:
        print(f"[PRE-SEARCH] semantic search error: {e}", flush=True)

    # ── Step 2: Recency fill up to 60 total ────────────────────────────────────
    for el in all_elements:
        if len(relevant_names) >= 60:
            break
        name = el.get("name", "")
        if name and name not in seen:
            relevant_names.append(name)
            seen.add(name)

    return {
        "entity_type_names": entity_type_names,
        "relationship_type_names": rel_type_names,
        "all_element_names": relevant_names,
        "context_mode": "relevant" if relevant_names else "recent",
        "focused_element_name": focused_element_name,
        "focused_element_type": focused_element_type,
    }


def parse_intent(user_text: str, light_context: dict, history: list[dict]) -> dict:
    ctx_mode = light_context.get("context_mode", "recent")
    elements_label = (
        "Known elements (focused element + neighbors + same-type + semantic matches)"
        if light_context.get("focused_element_name")
        else (
            "Known elements (semantically relevant to this query)"
            if ctx_mode == "relevant"
            else "Known elements"
        )
    )

    focused_hint = ""
    if light_context.get("focused_element_name"):
        focused_hint = (
            f"CURRENTLY FOCUSED ELEMENT: \"{light_context['focused_element_name']}\""
            f" (type: {light_context.get('focused_element_type', '?')})\n"
            f"The user is actively viewing this element. Their prompt very likely concerns it "
            f"or one of its direct neighbors. Prioritize updating/querying this element before "
            f"creating new ones.\n\n"
        )

    context = (
        f"{focused_hint}"
        f"Known entity types: {light_context.get('entity_type_names', [])}\n"
        f"Known relationship types: {light_context.get('relationship_type_names', [])}\n"
        f"{elements_label}: {light_context.get('all_element_names', [])}"
    )
    user_msg = (
        f"{context}\n\n"
        f"IMPORTANT: Respond ONLY with a JSON object in the format "
        f'{{ "actions": [ ... ] }}. No markdown, no explanation, just JSON.\n\n'
        f"User input: {user_text}"
    )

    raw = _chat_with_history(PLANNER_SYSTEM, history, user_msg)
    print(f"[PLANNER] raw[:400] = {raw[:400]!r}", flush=True)

    result = _safe_parse_json(raw)

    # LLM sometimes returns a single action dict instead of {"actions": [...]}
    if isinstance(result, dict) and "type" in result and "actions" not in result:
        print("[PLANNER] single-action dict — wrapping", flush=True)
        result = {"actions": [result]}

    actions = result.get("actions") if isinstance(result, dict) else []
    print(f"[PLANNER] parsed {len(actions or [])} action(s)", flush=True)

    # Retry once with a stripped-down prompt when the first pass returns nothing
    if not actions:
        print("[PLANNER] empty — retrying with simpler prompt", flush=True)
        simple_msg = (
            f"Entity types in graph: {light_context.get('entity_type_names', [])}\n"
            f"Elements in graph: {light_context.get('all_element_names', [])}\n\n"
            f"Request: {user_text}\n\n"
            f'Return ONLY: {{ "actions": [ ... ] }}'
        )
        raw2 = _chat(PLANNER_SYSTEM, simple_msg)
        print(f"[PLANNER] retry raw[:400] = {raw2[:400]!r}", flush=True)
        result2 = _safe_parse_json(raw2)
        if isinstance(result2, dict) and "type" in result2 and "actions" not in result2:
            result2 = {"actions": [result2]}
        if result2.get("actions"):
            return result2

    return result if isinstance(result, dict) else {"actions": []}


# ── New-entity-type detection (for confirmation flow) ─────────────────────────

def _detect_new_entity_types(actions: list[dict], instance_id: str) -> list[str]:
    """
    Return names of entity types in the action list that have no semantic
    match (similarity < 0.50) among existing types (within instance).
    Only triggers when there are already >= 2 entity types in the DB.
    """
    existing = db.list_entity_types(instance_id)
    if len(existing) < 2:
        # Empty or very small graph → auto-create everything, no confirmation
        return []

    existing_names = {e["name"].lower() for e in existing}
    new_types: list[str] = []

    for action in actions:
        if action.get("type") != "create_entity_type":
            continue
        name = action.get("name", "").strip()
        if not name:
            continue
        if name.lower() in existing_names:
            continue

        # Semantic check
        embedding = db.embed(db._entity_embed_text(name, ""))
        matches = db.semantic_search_entity_types(embedding, instance_id, threshold=0.50, count=1)
        sim = matches[0].get("similarity", 0.0) if matches else 0.0
        if sim < 0.50:
            new_types.append(name)

    return new_types


# ── Emergent Schema: Auto-Ensure helpers ───────────────────────────────────────

_INFER_DESC_SYSTEM = (
    "You are a business knowledge graph architect. "
    "Write a concise 1-sentence description for the given entity type, "
    "relationship type, or concept. "
    "Return JSON: { \"description\": \"<sentence>\" }"
)


def _infer_description(name: str, context: str = "") -> str:
    user_msg = f'Name: "{name}"' + (f"\nContext: {context}" if context else "")
    result = _json_chat(_INFER_DESC_SYSTEM, user_msg)
    if isinstance(result, dict):
        return result.get("description") or f"Auto-generated type: {name}."
    return f"Auto-generated type: {name}."


def _auto_ensure_entity_type(
    name: str,
    cache: dict[str, int],
    instance_id: str,
    context: str = "",
) -> tuple[int, bool, str]:
    """Returns (entity_type_id, was_created, display_name)."""
    eid = _resolve_entity_type(name, cache, instance_id)
    if eid is not None:
        return eid, False, name

    embedding = db.embed(db._entity_embed_text(name, ""))
    matches = db.semantic_search_entity_types(embedding, instance_id, threshold=0.70, count=1)
    if matches and isinstance(matches[0], dict):
        sim = matches[0].get("similarity", 0.0)
        if sim >= 0.72:
            existing = matches[0]
            eid = existing.get("id")
            cache[name.lower()] = eid
            return eid, False, existing.get("name", name)

    description = _infer_description(name, context)
    entity = db.create_entity_type(name, description, instance_id)
    eid = entity.get("id")
    cache[name.lower()] = eid
    return eid, True, name


def _auto_ensure_rel_type(
    name: str,
    from_type_id: int,
    to_type_id: int,
    instance_id: str,
) -> tuple[int, bool]:
    """Returns (rel_type_id, was_created)."""
    rel_types = db.list_relationship_types(instance_id)
    rel_map = {r["name"].lower(): r for r in rel_types}

    if name.lower() in rel_map:
        return rel_map[name.lower()]["id"], False

    normalised = name.lower().replace(" ", "_").replace("-", "_")
    for key, robj in rel_map.items():
        key_norm = key.replace(" ", "_").replace("-", "_")
        if normalised in key_norm or key_norm in normalised:
            return robj["id"], False

    description = _infer_description(name, "A relationship type in a business knowledge graph.")
    rel = db.create_relationship_type(name.upper(), description, from_type_id, to_type_id, instance_id)
    return rel.get("id"), True


# ── Element / entity-type resolution helpers ───────────────────────────────────

def _resolve_elements(
    name: str,
    instance_id: str,
    threshold: float = 0.70,
    entity_type_id: Optional[int] = None,
) -> list[dict]:
    if not name:
        return []
    results = db.find_elements_by_name(name, instance_id, threshold=threshold)

    # Prefer exact-name matches so "2026" never resolves to "Training Session March 2026"
    exact = [r for r in results if r.get("name", "").lower() == name.lower()]
    if exact:
        results = exact
    elif results:
        # Sort: shorter names first (closer to the search term)
        results = sorted(results, key=lambda r: len(r.get("name", "")))

    # Filter by entity type when the caller specifies one
    if entity_type_id is not None:
        typed = [r for r in results if r.get("entity_type_id") == entity_type_id]
        if typed:
            results = typed

    return results


def _resolve_entity_type(name: str, cache: dict[str, int], instance_id: str) -> Optional[int]:
    if not name:
        return None
    if name.lower() in cache:
        return cache[name.lower()]
    for key, eid in cache.items():
        if name.lower() in key or key in name.lower():
            return eid
    embedding = db.embed(name)
    matches = db.semantic_search_entity_types(embedding, instance_id, threshold=0.65, count=1)
    if matches and isinstance(matches[0], dict):
        return matches[0].get("id")
    return None


# ── Entity schema store (in-memory) ───────────────────────────────────────────

_ENTITY_FIELD_SCHEMA: dict[str, dict[str, str]] = {}


def handle_update_entity_schema(entity_type_name: str, new_fields: dict) -> str:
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
    return f"📐 **Schema updated for \"{entity_type_name}\":** registered {field_summary}."


# ── Entity-level ontology expansion ───────────────────────────────────────────

_ENTITY_DESCRIPTION_SYSTEM = """You are an ontology engineer. Given a set of elements belonging to an entity type, \
analyse their names, field keys/values, and graph relationships, then write a rich semantic description of the entity type.

The description MUST:
1. Define what this entity type represents in the domain.
2. List the key field dimensions observed (e.g. "type", "score", "status") and what they mean.
3. Note recurring subtypes, categories, or standards seen across elements.
4. Describe the role this entity type plays in the graph (what it connects to, how it is used).
5. Be a single concise business-ready paragraph (3–6 sentences). No bullet lists.

Return ONLY JSON: { "description": "<paragraph>" }"""


def handle_update_entity_type_description(entity_type_name: str, instance_id: str) -> str:
    """
    Scan all elements of an entity type and use the LLM to synthesise an
    enriched semantic description, then persist it back to the ontology.
    """
    entity_types = db.list_entity_types(instance_id)
    et_obj = None
    for et in entity_types:
        if et["name"].lower() == entity_type_name.lower():
            et_obj = et
            break
    if et_obj is None:
        for et in entity_types:
            if entity_type_name.lower() in et["name"].lower() or et["name"].lower() in entity_type_name.lower():
                et_obj = et
                break
    if et_obj is None:
        known = [e["name"] for e in entity_types]
        return f"❌ Could not find entity type **\"{entity_type_name}\"**. Known: {known}"

    all_els = db.list_elements(instance_id)
    elements = [e for e in all_els if e.get("entity_type_id") == et_obj["id"]]
    if not elements:
        return (
            f"ℹ️ No elements found for entity type **\"{et_obj['name']}\"** "
            f"— description unchanged. Add some elements first."
        )

    all_rels = db.list_element_relationships(instance_id)
    el_id_to_name = {e["id"]: e["name"] for e in all_els}
    rel_type_map = {rt["id"]: rt["name"] for rt in db.list_relationship_types(instance_id)}

    summaries = []
    for el in elements[:40]:  # cap at 40 to keep prompt manageable
        fields = el.get("fields") or {}
        flat_fields = {
            k: (v.get("value") if isinstance(v, dict) else v)
            for k, v in fields.items()
        }
        related = []
        for r in all_rels:
            if r.get("from_element_id") == el["id"]:
                to_name = el_id_to_name.get(r.get("to_element_id"), "?")
                rt = rel_type_map.get(r.get("relationship_type_id"), "RELATED_TO")
                related.append(f"→{rt}→ {to_name}")
            elif r.get("to_element_id") == el["id"]:
                from_name = el_id_to_name.get(r.get("from_element_id"), "?")
                rt = rel_type_map.get(r.get("relationship_type_id"), "RELATED_TO")
                related.append(f"{from_name} →{rt}→ (this)")
        summaries.append({
            "name": el["name"],
            "fields": flat_fields,
            "relationships": related[:6],
        })

    user_msg = (
        f"Entity Type: \"{et_obj['name']}\"\n"
        f"Current description: \"{et_obj.get('description', '')}\"\n\n"
        f"Elements ({len(elements)} total, showing {len(summaries)}):\n"
        + json.dumps(summaries, indent=2, default=str)
    )

    result = _json_chat(_ENTITY_DESCRIPTION_SYSTEM, user_msg)
    new_desc = (result.get("description") or "").strip()
    if not new_desc:
        return "❌ LLM did not return a valid description — try again."

    success = db.update_entity_type_description(et_obj["id"], new_desc)
    if not success:
        return f"❌ Failed to save description for **\"{et_obj['name']}\"**."

    return (
        f"🧠 **Ontology updated for \"{et_obj['name']}\"** "
        f"_(based on {len(elements)} element(s))_:\n\n"
        f"> {new_desc}"
    )


# ── Field type inference ───────────────────────────────────────────────────────

_DATE_PATTERNS = [
    r"^\d{4}-\d{2}-\d{2}$",
    r"^\d{2}/\d{2}/\d{4}$",
    r"^\d{2}-\d{2}-\d{4}$",
]


def _infer_field_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        for pattern in _DATE_PATTERNS:
            if re.match(pattern, value.strip()):
                return "date"
        try:
            float(value.replace(",", ".").replace("%", ""))
            return "number"
        except (ValueError, AttributeError):
            pass
    return "text"


# ── Priority handlers ──────────────────────────────────────────────────────────

def handle_invert_relationship(from_name: str, to_name: str, rel_type_name: str, instance_id: str) -> str:
    all_from = _resolve_elements(from_name, instance_id)
    all_to = _resolve_elements(to_name, instance_id)
    if not all_from:
        return f"❌ Could not find any element matching **\"{from_name}\"**."
    if not all_to:
        return f"❌ Could not find any element matching **\"{to_name}\"**."

    rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types(instance_id)}
    rel_type_id = rel_map.get(rel_type_name.lower()) if rel_type_name else None

    parts = []
    found_any = False
    for el_a in all_from:
        for el_b in all_to:
            r = db.invert_relationship(el_a["id"], el_b["id"], rel_type_id, instance_id)
            if r.get("inverted"):
                found_any = True
                parts.append(
                    f"🔀 **{rel_type_name or 'Relationship'}** now goes "
                    f"**\"{el_b['name']}\" → \"{el_a['name']}\"**"
                )
            else:
                r2 = db.invert_relationship(el_b["id"], el_a["id"], rel_type_id, instance_id)
                if r2.get("inverted"):
                    found_any = True
                    parts.append(
                        f"🔀 **{rel_type_name or 'Relationship'}** now goes "
                        f"**\"{el_a['name']}\" → \"{el_b['name']}\"**"
                    )

    if not found_any:
        return f"ℹ️ No relationship found between **\"{from_name}\"** and **\"{to_name}\"**."
    return "\n".join(parts)


def handle_delete_element(name: str, instance_id: str, entity_type_hint: str = "") -> str:
    candidates = _resolve_elements(name, instance_id)
    if not candidates:
        return f"❌ No element found matching **\"{name}\"**."
    if entity_type_hint:
        entity_map = {e["name"].lower(): e["id"] for e in db.list_entity_types(instance_id)}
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
        f"🗑 **Deleted \"{target['name']}\"** and all its relationships."
        + (f"\nℹ️ Also found: {hint} — say 'delete them' if you meant those." if hint else "")
    )


def handle_delete_relationship(from_name: str, to_name: str, rel_type_name: str, instance_id: str) -> str:
    all_from = _resolve_elements(from_name, instance_id)
    all_to = _resolve_elements(to_name, instance_id)
    if not all_from:
        return f"❌ Could not find any element matching **\"{from_name}\"**."
    if not all_to:
        return f"❌ Could not find any element matching **\"{to_name}\"**."

    rel_map = {r["name"].lower(): r["id"] for r in db.list_relationship_types(instance_id)}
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
    return (
        f"ℹ️ No **\"{rel_label}\"** links found between "
        f"**\"{from_name}\"** and **\"{to_name}\"**."
    )


def handle_merge_elements(name: str, instance_id: str) -> str:
    result = db.merge_elements_by_name(name, instance_id)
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


def handle_link_same_as(element_a_name: str, element_b_name: str, instance_id: str) -> str:
    ca = _resolve_elements(element_a_name, instance_id)
    cb = _resolve_elements(element_b_name, instance_id)
    if not ca:
        return f"❌ Could not find element **\"{element_a_name}\"**."
    if not cb:
        return f"❌ Could not find element **\"{element_b_name}\"**."
    el_a, el_b = ca[0], cb[0]
    if el_a["id"] == el_b["id"]:
        return "ℹ️ Both names resolved to the same record — no link needed."
    rel_type_id = db.get_or_create_same_as_rel_type(el_a["entity_type_id"])
    if rel_type_id is None:
        return "❌ Could not create SAME_AS relationship type."
    db.create_element_relationship(
        el_a["id"], el_b["id"], rel_type_id,
        f'"{el_a["name"]}" and "{el_b["name"]}" refer to the same real-world entity.',
        instance_id,
    )
    return (
        f"🔗 **Linked \"{el_a['name']}\" ↔ \"{el_b['name']}\" via SAME_AS.**\n"
        f"Say **'merge {el_a['name']}'** to consolidate into one record."
    )


def handle_wipe_kb(instance_id: str) -> str:
    """Erase all elements, entity types, and relationship types for the instance."""
    counts = db.wipe_instance_data(instance_id)
    if any(v < 0 for v in counts.values()):
        return "❌ Wipe encountered errors on some tables — check server logs."
    rels    = counts.get("element_relationships", 0)
    els     = counts.get("elements", 0)
    rel_tys = counts.get("ontology_relationships", 0)
    ent_tys = counts.get("ontology_entities", 0)
    return (
        f"🗑️ **Knowledge base wiped.**\n\n"
        f"Removed: {els} element(s), {rels} relationship(s), "
        f"{ent_tys} entity type(s), {rel_tys} relationship type(s).\n\n"
        f"The knowledge base is now empty — start a fresh story any time."
    )


def handle_migrate_to_entity_type(target_et_name: str, instance_id: str) -> str:
    """
    Extract fields from elements of OTHER entity types into new elements of
    `target_et_name`, linking them back. Used after the system surfaces a
    💡 Migration available prompt.
    """
    # Resolve target entity type
    entity_types = db.list_entity_types(instance_id)
    target_et = next(
        (e for e in entity_types if e["name"].lower() == target_et_name.lower()), None
    )
    if target_et is None:
        target_et = next(
            (e for e in entity_types
             if target_et_name.lower() in e["name"].lower()
             or e["name"].lower() in target_et_name.lower()),
            None,
        )
    if target_et is None:
        return f"❌ Could not find entity type matching **\"{target_et_name}\"**."

    et_id = target_et["id"]
    et_name = target_et["name"]

    # Derive schema keys from existing elements of this type
    existing_typed = db.list_elements(instance_id, entity_type_id=et_id)
    schema_keys: set[str] = set()
    for el in existing_typed:
        schema_keys.update((el.get("fields") or {}).keys())

    if not schema_keys:
        return (
            f"ℹ️ **{et_name}** has no registered field schema yet — "
            "add at least one element first so I know which fields to extract."
        )

    # Find candidates in other entity types
    candidates = db.find_elements_with_field_keys(
        list(schema_keys), instance_id, exclude_entity_type_id=et_id
    )
    if not candidates:
        return (
            f"ℹ️ No elements with fields **{', '.join(sorted(schema_keys))}** "
            f"found outside of **{et_name}**. Nothing to migrate."
        )

    rel_type_name = f"HAS_{et_name.upper().replace(' ', '_')}"
    created_count = 0
    msgs: list[str] = []

    # Build a one-off entity_type_cache for _auto_ensure_rel_type
    _et_cache_mig: dict[str, int] = {
        e["name"].lower(): e["id"] for e in db.list_entity_types(instance_id)
    }

    for candidate in candidates:
        src_fields: dict = candidate.get("fields") or {}
        migrated_fields = {k: v for k, v in src_fields.items() if k in schema_keys}
        remaining_fields = {k: v for k, v in src_fields.items() if k not in schema_keys}

        # Build a descriptive name for the new element (e.g. "Ronaldo Nazário 1996/97")
        season_val = None
        for key in ("season", "year", "period", "date"):
            if key in migrated_fields:
                v = migrated_fields[key]
                season_val = v.get("value", v) if isinstance(v, dict) else v
                break
        new_name = (
            f"{candidate['name']} {season_val}" if season_val
            else f"{candidate['name']} — {et_name}"
        )

        # Idempotency: skip if already exists under the target type
        already = db.find_element_by_exact_name(new_name, et_id, instance_id)
        if already:
            msgs.append(f"ℹ️ **\"{new_name}\"** ({et_name}) already exists — skipped.")
            continue

        new_el = db.create_element(new_name, et_id, migrated_fields, instance_id)
        if not new_el:
            msgs.append(f"❌ Failed to create **\"{new_name}\"**.")
            continue

        created_count += 1
        msgs.append(f"✅ Created **\"{new_name}\"** ({et_name}).")

        # Link original element → new typed element
        src_et_id = candidate["entity_type_id"]
        rel_id, _ = _auto_ensure_rel_type(rel_type_name, src_et_id, et_id, instance_id)
        if rel_id:
            db.create_element_relationship(
                candidate["id"], new_el["id"], rel_id,
                f"{candidate['name']} has the {et_name} record \"{new_name}\".",
                instance_id,
            )
            msgs.append(
                f"   ↳ Linked **\"{candidate['name']}\"** → **\"{new_name}\"** "
                f"via **{rel_type_name}**."
            )

        # Strip migrated fields from source element
        if remaining_fields != src_fields:
            db.force_set_element_fields(candidate["id"], remaining_fields)
            stripped = ", ".join(sorted(schema_keys))
            msgs.append(f"   ↳ Removed `{stripped}` from **\"{candidate['name']}\"**.")

    summary = (
        f"🔀 **Migration complete** — created {created_count} **{et_name}** record(s).\n\n"
        + "\n".join(msgs)
    )
    return summary


def handle_find_duplicates(entity_type: str, instance_id: str) -> str:
    """Scan an entity type for likely duplicate elements using embedding similarity."""
    entity_types = db.list_entity_types(instance_id)
    et_obj = None
    for et in entity_types:
        if et["name"].lower() == entity_type.lower():
            et_obj = et
            break
    if et_obj is None:
        for et in entity_types:
            if entity_type.lower() in et["name"].lower() or et["name"].lower() in entity_type.lower():
                et_obj = et
                break
    if et_obj is None:
        return f"❌ Could not find entity type **\"{entity_type}\"**. Known types: {[e['name'] for e in entity_types]}"

    print(f"[FIND_DUPLICATES] Scanning {et_obj['name']} (id={et_obj['id']})…", flush=True)
    pairs = db.find_duplicates_in_entity_type(et_obj["id"], instance_id, threshold=0.82)

    if not pairs:
        all_els = [e for e in db.list_elements(instance_id) if e.get("entity_type_id") == et_obj["id"]]
        return (
            f"✅ No duplicates found among the **{len(all_els)} {et_obj['name']}** element(s) "
            f"(similarity threshold: 82%)."
        )

    lines = [
        f"🔍 Found **{len(pairs)} likely duplicate pair(s)** among **{et_obj['name']}** elements:\n"
    ]
    for i, g in enumerate(pairs, 1):
        a, b = g["a"], g["b"]
        sim_pct = int(g["similarity"] * 100)
        a_fields = set((a.get("fields") or {}).keys())
        b_fields = set((b.get("fields") or {}).keys())
        shared = a_fields & b_fields
        extra_a = a_fields - b_fields
        extra_b = b_fields - a_fields
        field_note = ""
        if shared:
            field_note += f" | Shared fields: {', '.join(sorted(shared))}"
        if extra_a:
            field_note += f" | Only in A: {', '.join(sorted(extra_a))}"
        if extra_b:
            field_note += f" | Only in B: {', '.join(sorted(extra_b))}"
        lines.append(
            f"**{i}.** **\"{a['name']}\"** ↔ **\"{b['name']}\"** — {sim_pct}% similar{field_note}\n"
            f"   → To merge: *\"merge {a['name']} with {b['name']}\"*"
        )

    lines.append(
        f"\n💡 To merge a specific pair say: *\"merge [A] with [B]\"*\n"
        f"To merge all duplicates at once, say: *\"merge all duplicate {et_obj['name']}s\"*"
    )
    return "\n".join(lines)


def _connection_count(el_id: int, all_rels: list[dict]) -> int:
    """Count how many relationships this element participates in."""
    return sum(
        1 for r in all_rels
        if r.get("from_element_id") == el_id or r.get("to_element_id") == el_id
    )


def handle_merge_two_elements(
    element_a_name: str,
    element_b_name: str,
    instance_id: str,
    prefer_connected: bool = True,
) -> str:
    """
    Merge two named elements.
    - When both names are the same, picks two DISTINCT records (catches same-name clones).
    - Survivor is whichever element has MORE connections (prefer_connected=True, default).
      Tie-break: smaller ID (older record).
    - Fields: survivor keeps its own values; unique fields from the loser are added
      (union merge — never overwrites survivor's data).
    """
    same_name = element_a_name.strip().lower() == element_b_name.strip().lower()
    ca = _resolve_elements(element_a_name, instance_id)
    cb = _resolve_elements(element_b_name, instance_id)

    if not ca:
        return f"❌ Could not find **\"{element_a_name}\"**."
    if not cb:
        return f"❌ Could not find **\"{element_b_name}\"**."

    if same_name or ca[0]["id"] == cb[0]["id"]:
        # Pool all candidates with this name and pick two DISTINCT elements
        by_id: dict[int, dict] = {}
        for el in ca + cb:
            by_id[el["id"]] = el
        distinct = list(by_id.values())
        if len(distinct) < 2:
            return (
                f"ℹ️ Only one record found for **\"{element_a_name}\"** — nothing to merge."
            )
        el_a, el_b = distinct[0], distinct[1]
    else:
        el_a, el_b = ca[0], cb[0]

    # ── Choose survivor by connection count ───────────────────────────────────
    if prefer_connected:
        all_rels = db.list_element_relationships(instance_id)
        a_conn = _connection_count(el_a["id"], all_rels)
        b_conn = _connection_count(el_b["id"], all_rels)
        if b_conn > a_conn:
            # Swap: el_b is more connected → it becomes survivor
            el_a, el_b = el_b, el_a
        elif a_conn == b_conn:
            # Tie: older (smaller ID) is survivor
            if el_b["id"] < el_a["id"]:
                el_a, el_b = el_b, el_a

    survivor_id = el_a["id"]
    to_delete_id = el_b["id"]
    survivor_name = el_a["name"]
    deleted_name = el_b["name"]

    result = db.merge_elements_by_ids(survivor_id, to_delete_id)
    if not result.get("merged"):
        return f"❌ Merge failed: {result.get('reason', 'Unknown error')}"

    # ── Preserve deleted element's name as also_known_as on the survivor ──────
    alias_note = ""
    if deleted_name.strip().lower() != survivor_name.strip().lower():
        db.add_alias_to_element(survivor_id, deleted_name)
        alias_note = f"\n`also_known_as` field updated → **\"{deleted_name}\"** preserved as alias."

    conn_note = ""
    if prefer_connected:
        a_c = _connection_count(survivor_id, db.list_element_relationships(instance_id))
        conn_note = f" (kept as survivor: {a_c} connection(s))"

    return (
        f"⚡ **Merged \"{deleted_name}\" → \"{survivor_name}\"{conn_note}.**\n"
        f"Survivor now has **{result['total_fields_after_merge']} field(s)**. "
        f"All relationships retargeted to **\"{survivor_name}\"**.{alias_note}"
    )


# ── Element reconciliation ─────────────────────────────────────────────────────

def reconcile_element_semantic(name: str, entity_type_id: int, instance_id: str) -> dict:
    # ── Step 0: exact case-insensitive name match (immune to embedding drift) ──
    # Elements are stored with embeddings of "name + fields", so querying with
    # just "name" gives ~70-75% similarity — below the 0.85 threshold — causing
    # false duplicates for any element that has fields. Direct DB lookup solves this.
    exact = db.find_element_by_exact_name(name.strip(), entity_type_id, instance_id)
    if exact:
        return {"verdict": "update", "match": exact, "similarity": 1.0}

    # ── Step 1: semantic search (catches near-matches / aliases) ─────────────
    embedding = db.embed(name)
    matches = db.semantic_search_elements_in_entity(
        embedding, entity_type_id, instance_id, threshold=0.70, count=5
    )
    if not matches:
        return {"verdict": "new", "match": None, "similarity": 0.0}
    best = matches[0] if isinstance(matches[0], dict) else {}
    sim = best.get("similarity", 0.0)
    if sim >= 0.82:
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
    """Normalise fields to { value, type, description } and fill in any gaps."""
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

def execute_query_plan(plan: list[dict], question: str, instance_id: str) -> str:
    all_elements = db.list_elements(instance_id)
    all_entity_types = {e["id"]: e["name"] for e in db.list_entity_types(instance_id)}
    # Pre-load relationships once (needed for TRAVERSE_RELATIONSHIPS)
    all_rels = db.list_element_relationships(instance_id)
    el_id_map = {e["id"]: e for e in all_elements}
    result_set: list[dict] = list(all_elements)
    calc_result: Any = None
    calc_field: str = ""
    calc_agg: str = ""
    group_calc_result: Optional[list] = None  # for GROUP_CALCULATE
    _filter_unconnected_applied: bool = False
    _filter_unconnected_anchor: str = ""

    for step in plan:
        op = step.get("operation", "")

        if op == "FILTER_ELEMENTS":
            entity_type_name = step.get("entity_type", "")
            if entity_type_name:
                type_id_map = {v.lower(): k for k, v in all_entity_types.items()}
                et_id = type_id_map.get(entity_type_name.lower())
                if et_id is None:
                    for ename_lower, eid in type_id_map.items():
                        if entity_type_name.lower() in ename_lower or ename_lower in entity_type_name.lower():
                            et_id = eid
                            break
                if et_id is not None:
                    result_set = [e for e in result_set if e.get("entity_type_id") == et_id]

            for cond in step.get("conditions", []):
                field = cond.get("field", "")
                operator = cond.get("operator", "eq")
                cond_val = cond.get("value")
                filtered = []
                for el in result_set:
                    # Special case: search on the element's own name
                    if field.lower() in ("name", "element_name"):
                        el_val = el.get("name", "")
                        try:
                            if operator == "contains":
                                if str(cond_val).lower() in str(el_val).lower():
                                    filtered.append(el)
                            elif operator == "eq":
                                if str(el_val).lower() == str(cond_val).lower():
                                    filtered.append(el)
                        except (ValueError, TypeError):
                            pass
                        continue
                    # Standard field lookup
                    fields = el.get("fields") or {}
                    fd = fields.get(field)
                    if fd is None:
                        continue
                    el_val = fd.get("value") if isinstance(fd, dict) else fd
                    try:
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
                if step.get("conditions"):
                    result_set = filtered

        elif op == "TRAVERSE_RELATIONSHIPS":
            direction = step.get("direction", "any")
            rel_type_filter = (step.get("relationship_type") or "").lower()
            return_entity_type = (step.get("return_entity_type") or "").lower()

            # Resolve optional relationship type filter to an ID
            rel_type_id_filter: Optional[int] = None
            if rel_type_filter:
                for rt in db.list_relationship_types(instance_id):
                    if rt["name"].lower() == rel_type_filter:
                        rel_type_id_filter = rt["id"]
                        break

            result_ids = {e["id"] for e in result_set}
            traversed_ids: set[int] = set()

            for rel in all_rels:
                if rel_type_id_filter and rel.get("relationship_type_id") != rel_type_id_filter:
                    continue
                from_id = rel.get("from_element_id")
                to_id = rel.get("to_element_id")
                # incoming: result_set nodes are TO end → return FROM nodes (who points TO them)
                if direction in ("incoming", "any") and to_id in result_ids and from_id:
                    traversed_ids.add(from_id)
                # outgoing: result_set nodes are FROM end → return TO nodes
                if direction in ("outgoing", "any") and from_id in result_ids and to_id:
                    traversed_ids.add(to_id)

            result_set = [el_id_map[eid] for eid in traversed_ids if eid in el_id_map]

            # Optional: filter traversed nodes to a specific entity type
            if return_entity_type:
                type_id_map_lower = {v.lower(): k for k, v in all_entity_types.items()}
                target_type_id = type_id_map_lower.get(return_entity_type)
                if target_type_id:
                    result_set = [e for e in result_set if e.get("entity_type_id") == target_type_id]

            print(f"[TRAVERSE] direction={direction} → {len(result_set)} element(s)", flush=True)

        elif op == "FILTER_UNCONNECTED":
            # Keep only elements in result_set that have NO edge to/from the anchor element.
            anchor_name = step.get("anchor_element", "")
            direction = step.get("direction", "any")  # "to" = result→anchor, "from" = anchor→result
            rel_type_filter = (step.get("relationship_type") or "").lower()

            # Resolve anchor element(s) by name
            anchor_candidates = _resolve_elements(anchor_name, instance_id, threshold=0.70) if anchor_name else []
            if not anchor_candidates:
                # Can't resolve anchor — log and leave result_set unchanged
                print(f"[FILTER_UNCONNECTED] Could not resolve anchor '{anchor_name}' — skipping filter", flush=True)
            else:
                anchor_ids = {e["id"] for e in anchor_candidates}

                # Resolve optional relationship type filter
                rt_id_filter: Optional[int] = None
                if rel_type_filter:
                    for rt in db.list_relationship_types(instance_id):
                        if rt["name"].lower() == rel_type_filter:
                            rt_id_filter = rt["id"]
                            break

                connected_ids: set[int] = set()
                for rel in all_rels:
                    if rt_id_filter and rel.get("relationship_type_id") != rt_id_filter:
                        continue
                    from_id = rel.get("from_element_id")
                    to_id = rel.get("to_element_id")
                    for res_el in result_set:
                        res_id = res_el["id"]
                        if direction in ("to", "any"):   # result → anchor
                            if from_id == res_id and to_id in anchor_ids:
                                connected_ids.add(res_id)
                        if direction in ("from", "any"):  # anchor → result
                            if from_id in anchor_ids and to_id == res_id:
                                connected_ids.add(res_id)

                before = len(result_set)
                result_set = [e for e in result_set if e["id"] not in connected_ids]
                _filter_unconnected_applied = True
                _filter_unconnected_anchor = anchor_name
                print(f"[FILTER_UNCONNECTED] anchor='{anchor_name}' direction={direction} — {before} → {len(result_set)} element(s)", flush=True)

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

        elif op == "GROUP_CALCULATE":
            # Per-parent aggregation: for each element in result_set, traverse to
            # child nodes and aggregate a field, returning one value per parent.
            gc_direction = step.get("direction", "outgoing")
            gc_rel_filter = (step.get("relationship_type") or "").lower()
            gc_return_type = (step.get("return_entity_type") or "").lower()
            gc_agg = step.get("aggregation", "SUM")
            gc_field = step.get("field", "")

            # Resolve optional relationship type filter to an ID
            gc_rel_type_id: Optional[int] = None
            if gc_rel_filter:
                for rt in db.list_relationship_types(instance_id):
                    if rt["name"].lower() == gc_rel_filter:
                        gc_rel_type_id = rt["id"]
                        break

            # Resolve optional child entity type filter
            gc_child_type_id: Optional[int] = None
            if gc_return_type:
                type_id_map_lower = {v.lower(): k for k, v in all_entity_types.items()}
                gc_child_type_id = type_id_map_lower.get(gc_return_type)

            group_calc_result = []
            for parent_el in result_set:
                parent_id = parent_el["id"]
                child_ids: set[int] = set()
                for rel in all_rels:
                    if gc_rel_type_id and rel.get("relationship_type_id") != gc_rel_type_id:
                        continue
                    from_id = rel.get("from_element_id")
                    to_id = rel.get("to_element_id")
                    if gc_direction in ("outgoing", "any") and from_id == parent_id and to_id:
                        child_ids.add(to_id)
                    if gc_direction in ("incoming", "any") and to_id == parent_id and from_id:
                        child_ids.add(from_id)

                child_els = [el_id_map[eid] for eid in child_ids if eid in el_id_map]
                if gc_child_type_id:
                    child_els = [e for e in child_els if e.get("entity_type_id") == gc_child_type_id]

                values: list[float] = []
                for el in child_els:
                    fields = el.get("fields") or {}
                    fd = fields.get(gc_field)
                    if fd is None:
                        continue
                    raw_val = fd.get("value") if isinstance(fd, dict) else fd
                    try:
                        values.append(float(str(raw_val).replace(",", ".").replace("%", "")))
                    except (ValueError, TypeError):
                        pass

                if gc_agg == "COUNT":
                    agg_val: Any = len(child_els)
                elif values:
                    if gc_agg == "SUM":
                        agg_val = sum(values)
                    elif gc_agg == "AVERAGE":
                        agg_val = round(sum(values) / len(values), 2)
                    elif gc_agg == "MAX":
                        agg_val = max(values)
                    elif gc_agg == "MIN":
                        agg_val = min(values)
                    else:
                        agg_val = sum(values)
                else:
                    agg_val = None  # no data for this parent

                group_calc_result.append((parent_el["name"], agg_val, len(child_els)))

            # Sort: those with data first, descending by value
            group_calc_result.sort(key=lambda x: (x[1] is None, -(x[1] or 0)))
            print(f"[GROUP_CALCULATE] {gc_agg}({gc_field}) → {len(group_calc_result)} groups", flush=True)

    # ── Return: GROUP_CALCULATE (ranked leaderboard) ──
    if group_calc_result is not None:
        lines = []
        for name, val, child_count in group_calc_result:
            if val is None:
                lines.append(f"- **{name}**: — *(no `{gc_field}` data across {child_count} period record(s))*")
            else:
                display = int(val) if isinstance(val, float) and val == int(val) else val
                lines.append(f"- **{name}**: {display} *(across {child_count} period record(s))*")
        header = f"**{gc_agg} of `{gc_field}` per element** ({len(group_calc_result)} group(s)):\n"
        return header + "\n".join(lines)

    if calc_result is not None:
        el_names = [e["name"] for e in result_set[:8]]
        names_str = ", ".join(el_names) + ("…" if len(result_set) > 8 else "")
        return (
            f"**{calc_agg}** of `{calc_field}` across **{len(result_set)} element(s)**: "
            f"**{calc_result}**\n\nElements included: {names_str or '(none matched)'}"
        )

    if result_set:
        el_names = [f"**{e['name']}**" for e in result_set[:10]]
        base_msg = (
            f"Found **{len(result_set)} element(s)** matching your query:\n"
            + ", ".join(el_names)
            + ("…" if len(result_set) > 10 else "")
        )
        if _filter_unconnected_applied:
            return base_msg + f"\n\n_(These elements have no connection to **\"{_filter_unconnected_anchor}\"**)_"
        return base_msg

    # 0-result case: give a meaningful answer instead of generic "not found"
    if _filter_unconnected_applied:
        return (
            f"✅ All elements in this set are already connected to **\"{_filter_unconnected_anchor}\"** — "
            f"no unconnected elements found."
        )

    return "No matching elements found for this query."


# ── Query answerer (LLM fallback) ──────────────────────────────────────────────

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
    instance_id: str = "",
) -> list[str]:
    """
    Create a relationship, guarding only against true duplicates and reverse
    conflicts on hierarchy types.

    IMPORTANT: An element CAN have multiple edges of the same type to
    DIFFERENT targets (e.g. a Project can be PART_OF both "2026" and "2027").
    We never delete other edges of the same type — that would destroy valid data.
    The only things we block are:
      1. Exact duplicate: (from_id, to_id, rel_type_id) already exists → skip.
      2. Reverse conflict on hierarchy types: if A→B exists, reject B→A.
    """
    msgs = []

    # ── 1. Block exact duplicate ───────────────────────────────────────────────
    try:
        dup_check = (
            db.get_client()
            .table("element_relationships")
            .select("id")
            .eq("from_element_id", from_id)
            .eq("to_element_id", to_id)
            .eq("relationship_type_id", rel_type_id)
            .execute()
        ).data or []
        if dup_check:
            msgs.append("ℹ️ That relationship already exists — skipped.")
            return msgs
    except Exception:
        pass

    # ── 2. Block reverse conflict on hierarchy types ───────────────────────────
    is_hierarchy = rel_type_name.lower().replace(" ", "_") in _HIERARCHY_REL_TYPES
    if is_hierarchy:
        conflict = db.delete_relationship(to_id, from_id, rel_type_id)
        if conflict.get("deleted"):
            msgs.append(f"⚠️ Removed conflicting reverse **{rel_type_name}** link.")

    rel = db.create_element_relationship(from_id, to_id, rel_type_id, description, instance_id)
    msgs.append("ok" if rel else "❌ Failed to save the relationship.")
    return msgs


# ── Auto-create missing element for relationship ───────────────────────────────

def _auto_create_element_for_rel(
    name: str,
    cache: dict[str, int],
    instance_id: str,
) -> Optional[dict]:
    """
    If an element referenced in a relationship doesn't exist in the DB,
    create it with a best-guess entity type inferred from name context.
    Returns the new element dict, or None if creation failed.
    """
    # Infer a reasonable entity type from the name (LLM or heuristic)
    guess_type = "Entity"  # generic fallback
    entity_type_id, _, resolved_type_name = _auto_ensure_entity_type(
        guess_type, cache, instance_id, context=f"Auto-created for element: '{name}'."
    )
    element = db.create_element(name, entity_type_id, {}, instance_id)
    return element if element else None


# ── Main orchestrator ──────────────────────────────────────────────────────────

def process_input(
    user_text: str,
    instance_id: str,
    chat_history: Optional[list[dict]] = None,
    confirmed: bool = False,
    pending_actions: Optional[list[dict]] = None,
    focused_element_id: Optional[int] = None,
) -> dict:
    """
    Main entry point.

    confirmed=True + pending_actions=<list>  → skip planning & confirmation check,
                                               execute the stored action list directly.
    confirmed=False (default)                → plan, check for new entity types,
                                               possibly return pending_confirmation.
    """
    history = (chat_history or [])[-10:]

    # ── Use stored pending actions if confirmed ────────────────────────────────
    if confirmed and pending_actions:
        actions = list(pending_actions)
    else:
        light_ctx = _build_relevant_context(user_text, instance_id, focused_element_id=focused_element_id)
        try:
            plan = parse_intent(user_text, light_ctx, history)
        except Exception as e:
            plan = {"actions": [{"type": "unknown", "message": f"Planning error: {e}"}]}

        if not isinstance(plan, dict):
            plan = {"actions": []}
        actions = plan.get("actions", [])
        if not isinstance(actions, list):
            actions = []

        # ── Confirmation check for truly new entity types ──────────────────────
        if not confirmed:
            new_type_names = _detect_new_entity_types(actions, instance_id)
            if new_type_names:
                count = len(new_type_names)
                plural = "s" if count > 1 else ""
                type_list = ", ".join(f"**\"{t}\"**" for t in new_type_names)
                msg = (
                    f"🤔 I'm about to create {count} new categor{('ies' if count > 1 else 'y')}: "
                    f"{type_list}.\n\n"
                    f"{'These don' if count > 1 else 'This doesn'}'t exist in your graph yet. "
                    f"Reply **yes** to proceed with everything, or **no** to cancel."
                )
                return {
                    "mode": "confirm",
                    "pending_confirmation": True,
                    "planned_actions": actions,
                    "message": msg,
                    "query_answer": None,
                }

    # ── Sort actions for guaranteed execution order ────────────────────────────
    actions = _sort_actions(actions)

    result = {
        "actions": actions,
        "pending_confirmation": False,
        "planned_actions": None,
        "message": "",
        "query_answer": None,
        "mode": "create",
    }
    messages: list[str] = []

    entity_type_cache: dict[str, int] = {
        e["name"].lower(): e["id"] for e in db.list_entity_types(instance_id)
    }

    # Within-batch element cache: key=(name.lower(), entity_type_id) → element dict
    # Prevents the same element being created twice when two actions reference it.
    _created_this_batch: dict[tuple, dict] = {}

    # Tracks entity types created this turn for post-loop migration detection
    _new_et_ids_this_turn: dict[int, str] = {}   # et_id → resolved_name

    for action in actions:
        if not isinstance(action, dict):
            continue
        atype = action.get("type")

        # ── PRIORITY 0: Corrections ────────────────────────────────────────────
        if atype == "invert_relationship":
            result["mode"] = "invert"
            messages.append(handle_invert_relationship(
                action.get("from_element", ""),
                action.get("to_element", ""),
                action.get("relationship_type", ""),
                instance_id,
            ))

        elif atype == "delete_element":
            result["mode"] = "delete"
            messages.append(handle_delete_element(
                action.get("name", ""),
                instance_id,
                action.get("entity_type", ""),
            ))

        elif atype == "delete_relationship":
            result["mode"] = "delete"
            messages.append(handle_delete_relationship(
                action.get("from_element", ""),
                action.get("to_element", ""),
                action.get("relationship_type", ""),
                instance_id,
            ))

        elif atype == "merge_elements":
            result["mode"] = "merge"
            messages.append(handle_merge_elements(action.get("name", ""), instance_id))

        elif atype == "merge_two_elements":
            result["mode"] = "merge"
            messages.append(handle_merge_two_elements(
                action.get("element_a", ""),
                action.get("element_b", ""),
                instance_id,
            ))

        elif atype == "find_duplicates":
            result["mode"] = "query"
            messages.append(handle_find_duplicates(action.get("entity_type", ""), instance_id))

        elif atype == "link_same_as":
            result["mode"] = "same_as"
            messages.append(handle_link_same_as(
                action.get("element_a", ""),
                action.get("element_b", ""),
                instance_id,
            ))

        # ── Query ──────────────────────────────────────────────────────────────
        elif atype == "query":
            result["mode"] = "query"
            plan_steps = action.get("plan", [])
            question = action.get("question", user_text)

            def _full_slice() -> dict:
                """Build a complete, relationship-aware data slice for the LLM."""
                all_els = db.list_elements(instance_id)
                all_rts = db.list_relationship_types(instance_id)
                all_raw_rels = db.list_element_relationships(instance_id)
                el_name_map = {e["id"]: e["name"] for e in all_els}
                rt_name_map = {r["id"]: r["name"] for r in all_rts}
                return {
                    "entity_types": db.list_entity_types(instance_id),
                    "relationship_types": all_rts,
                    "elements": all_els,
                    "relationships": [
                        {
                            "from": el_name_map.get(r["from_element_id"], f"id:{r['from_element_id']}"),
                            "type": rt_name_map.get(r["relationship_type_id"], "UNKNOWN"),
                            "to": el_name_map.get(r["to_element_id"], f"id:{r['to_element_id']}"),
                        }
                        for r in all_raw_rels
                    ],
                }

            if plan_steps:
                answer = execute_query_plan(plan_steps, question, instance_id)
                # If the structured plan found nothing, fall through to LLM
                if "No matching elements" in answer:
                    print("[QUERY] plan returned empty — falling back to LLM", flush=True)
                    answer = answer_query(question, _full_slice())
            else:
                answer = answer_query(question, _full_slice())

            result["query_answer"] = answer
            messages.append(f"**Answer:** {answer}")

        # ── Update Entity Schema ───────────────────────────────────────────────
        elif atype == "update_entity_schema":
            msg = handle_update_entity_schema(
                action.get("entity_type", ""),
                action.get("new_fields", {}),
            )
            messages.append(msg)

        # ── Update Entity Type Description (ontology expansion) ────────────────
        elif atype == "update_entity_type_description":
            result["mode"] = "ontology"
            msg = handle_update_entity_type_description(action.get("entity_type", ""), instance_id)
            messages.append(msg)

        # ── Wipe KB ────────────────────────────────────────────────────────────
        elif atype == "wipe_kb":
            result["mode"] = "delete"
            messages.append(handle_wipe_kb(instance_id))

        # ── Schema Migration ───────────────────────────────────────────────────
        elif atype == "migrate_to_entity_type":
            result["mode"] = "create"
            msg = handle_migrate_to_entity_type(action.get("entity_type", ""), instance_id)
            messages.append(msg)

        # ── Create Entity Type ─────────────────────────────────────────────────
        elif atype == "create_entity_type":
            name = action.get("name", "")
            description = action.get("description", "") or _infer_description(name)
            entity_type_id, was_created, resolved_name = _auto_ensure_entity_type(
                name, entity_type_cache, instance_id, context=description
            )
            if was_created:
                _new_et_ids_this_turn[entity_type_id] = resolved_name
                messages.append(
                    f"📋 **Registered new entity type \"{resolved_name}\".**\n> {description}"
                )
            else:
                messages.append(
                    f"ℹ️ Using existing entity type **\"{resolved_name}\"** — no duplicate created."
                )

        # ── Create Relationship Type ───────────────────────────────────────────
        elif atype == "create_relationship_type":
            name = action.get("name", "")
            from_et = action.get("from_entity_type", "")
            to_et = action.get("to_entity_type", "")
            from_type_id, _, _ = _auto_ensure_entity_type(from_et, entity_type_cache, instance_id)
            to_type_id, _, _ = _auto_ensure_entity_type(to_et, entity_type_cache, instance_id)
            rel_id, was_created = _auto_ensure_rel_type(name, from_type_id, to_type_id, instance_id)
            if was_created:
                messages.append(
                    f"📋 **Registered new relationship type \"{name.upper()}\"** "
                    f"({from_et} → {to_et})."
                )
            else:
                messages.append(f"ℹ️ Using existing relationship type **\"{name.upper()}\"**.")

        # ── Create / Update Element ────────────────────────────────────────────
        elif atype in ("create_element", "update_element"):
            entity_type_name = action.get("entity_type", "Unknown")
            element_name = action.get("name", "")
            raw_fields = action.get("fields", {})

            entity_type_id, type_was_created, resolved_type_name = _auto_ensure_entity_type(
                entity_type_name, entity_type_cache, instance_id,
                context=f"Used for element: '{element_name}'."
            )
            type_note = ""
            if type_was_created:
                type_note = (
                    f"📋 Registered **\"{resolved_type_name}\"** as a new category.\n"
                )

            # Within-batch dedup: if we already created this element earlier in
            # the same action list, update it instead of creating a duplicate.
            _batch_key = (element_name.lower(), entity_type_id)
            if _batch_key in _created_this_batch:
                existing_batch_el = _created_this_batch[_batch_key]
                element_id = existing_batch_el.get("id")
                enriched_new, new_keys = compute_update_delta(
                    existing_batch_el.get("fields") or {}, raw_fields, element_name, resolved_type_name
                )
                if new_keys:
                    db.update_element_fields(element_id, enriched_new)
                messages.append(
                    type_note +
                    f"🔄 **\"{element_name}\"** already created this batch — merged fields."
                )
                result["mode"] = "update"
            else:
                check = reconcile_element_semantic(element_name, entity_type_id, instance_id)

                if check["verdict"] == "update":
                    result["mode"] = "update"
                    matched_el = check["match"] or {}
                    element_id = matched_el.get("id")
                    current_fields = matched_el.get("fields") or {}
                    enriched_new, new_keys = compute_update_delta(
                        current_fields, raw_fields, element_name, resolved_type_name
                    )
                    db.update_element_fields(element_id, enriched_new)
                    # Register in batch cache using existing element
                    _created_this_batch[_batch_key] = {**matched_el, "id": element_id}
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
                    new_el = db.create_element(element_name, entity_type_id, enriched_fields, instance_id)
                    if new_el and isinstance(new_el, dict):
                        _created_this_batch[_batch_key] = new_el

                    field_lines = []
                    for k, v in enriched_fields.items():
                        ftype = v.get("type", "text") if isinstance(v, dict) else "text"
                        fval = v.get("value", "") if isinstance(v, dict) else v
                        fdesc = v.get("description", "") if isinstance(v, dict) else ""
                        field_lines.append(f"  - **{k}** `[{ftype}]`: `{fval}` — {fdesc}")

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
                        + ("\n".join(field_lines) if field_lines else "")
                        + hint
                    )

        # ── Bulk Update (update_set) ───────────────────────────────────────────
        elif atype == "update_set":
            entity_type_name = action.get("entity_type", "")
            filters = action.get("filters", {})
            update_fields_raw = action.get("update_fields", {})

            entity_type_id, _, resolved_type = _auto_ensure_entity_type(
                entity_type_name, entity_type_cache, instance_id
            )
            all_els = [e for e in db.list_elements(instance_id) if e.get("entity_type_id") == entity_type_id]

            def _matches_set_filters(el: dict, filt: dict) -> bool:
                if not filt:
                    return True
                el_fields = el.get("fields") or {}

                def _field_val(fd):
                    return fd.get("value", fd) if isinstance(fd, dict) else fd

                def _is_falsy_target(expected) -> bool:
                    """True when the expected value is falsy (False, 0, "", None)."""
                    if isinstance(expected, dict) and "operator" in expected:
                        return not expected.get("value")
                    return not expected

                def _compare(actual, expected) -> bool:
                    """Handle plain values (contains) and operator dicts (gt/lt/eq/…)."""
                    if isinstance(expected, dict) and "operator" in expected:
                        op = expected["operator"]
                        target = expected.get("value")
                        try:
                            a, t = float(actual), float(target)
                            if op == "gt":  return a > t
                            if op == "gte": return a >= t
                            if op == "lt":  return a < t
                            if op == "lte": return a <= t
                            if op == "eq":  return a == t
                        except (TypeError, ValueError):
                            pass
                        a_s, t_s = str(actual).lower(), str(target).lower()
                        if op in ("eq", "contains"): return t_s in a_s
                        return False
                    # Plain value → substring match
                    return str(expected).lower() in str(actual).lower()

                for key, expected in filt.items():
                    if key == "entity_type":
                        continue
                    if key == "name":
                        actual = el.get("name", "")
                        if not _compare(actual, expected):
                            return False
                    else:
                        # 1. Try exact field name (contains / comparison match on value)
                        if key in el_fields:
                            fv = _field_val(el_fields[key])
                            if _compare(fv, expected):
                                continue  # this filter passes
                        else:
                            # Field absent entirely — treat as falsy
                            if _is_falsy_target(expected):
                                continue  # absent field matches "certified=false"
                        # 2. Fallback: scan ALL field values for a match
                        any_match = any(
                            _compare(_field_val(fd), expected)
                            for fd in el_fields.values()
                        )
                        if not any_match:
                            # Last resort: if expected is falsy, absence = match
                            if _is_falsy_target(expected):
                                continue
                            return False
                return True

            matched_els = [el for el in all_els if _matches_set_filters(el, filters)]

            if not matched_els:
                filter_desc = ", ".join(f"{k}={v}" for k, v in filters.items()) or "all"
                messages.append(
                    f"⚠️ No **{resolved_type}** elements matched filters [{filter_desc}]."
                )
            else:
                # Normalize update_fields: scalar values → typed dict format
                normalized_fields: dict = {}
                for fname, fval in update_fields_raw.items():
                    if isinstance(fval, dict) and "value" in fval:
                        normalized_fields[fname] = fval
                    else:
                        # infer type from value
                        if isinstance(fval, bool):
                            ftype = "boolean"
                        elif isinstance(fval, (int, float)):
                            ftype = "number"
                        else:
                            ftype = "text"
                        normalized_fields[fname] = {
                            "value": fval,
                            "type": ftype,
                            "description": f"{fname} of {resolved_type}.",
                        }

                updated_count = 0
                for el in matched_els:
                    db.force_set_element_fields(el["id"], normalized_fields)
                    updated_count += 1

                field_summary = ", ".join(
                    f"**{k}** = `{v['value'] if isinstance(v, dict) else v}`"
                    for k, v in normalized_fields.items()
                )
                filter_desc = (
                    ", ".join(f"{k}={v}" for k, v in filters.items() if k != "entity_type")
                    or "all"
                )
                messages.append(
                    f"✅ Updated **{updated_count} {resolved_type}** element(s) "
                    f"[filter: {filter_desc}] → set {field_summary}"
                )
            result["mode"] = "update"

        # ── Create Element Relationship ────────────────────────────────────────
        elif atype == "create_element_relationship":
            from_name = action.get("from_element", "")
            to_name = action.get("to_element", "")
            rel_type_name = action.get("relationship_type", "RELATED_TO")
            description = action.get("description", "")

            # Optional entity type hints for disambiguation
            _from_et_name = action.get("from_entity_type", "")
            _to_et_name   = action.get("to_entity_type", "")
            _from_et_id = _resolve_entity_type(_from_et_name, entity_type_cache, instance_id) if _from_et_name else None
            _to_et_id   = _resolve_entity_type(_to_et_name,   entity_type_cache, instance_id) if _to_et_name   else None

            # Also check batch cache for elements created earlier in this batch
            _batch_from = _created_this_batch.get((from_name.lower(), _from_et_id))
            _batch_to   = _created_this_batch.get((to_name.lower(),   _to_et_id))

            from_candidates = (
                [_batch_from] if _batch_from
                else _resolve_elements(from_name, instance_id, entity_type_id=_from_et_id)
            )
            to_candidates = (
                [_batch_to] if _batch_to
                else _resolve_elements(to_name, instance_id, entity_type_id=_to_et_id)
            )

            # Auto-create missing elements rather than silently failing
            if not from_candidates:
                auto_el = _auto_create_element_for_rel(from_name, entity_type_cache, instance_id)
                if auto_el:
                    from_candidates = [auto_el]
                    messages.append(
                        f"⚡ Auto-created **\"{from_name}\"** as a generic entity "
                        f"(update it with more details anytime)."
                    )
                else:
                    messages.append(
                        f"⚠️ **\"{from_name}\"** not found and could not be auto-created. "
                        f"Add it first, then re-link."
                    )
                    continue

            if not to_candidates:
                auto_el = _auto_create_element_for_rel(to_name, entity_type_cache, instance_id)
                if auto_el:
                    to_candidates = [auto_el]
                    messages.append(
                        f"⚡ Auto-created **\"{to_name}\"** as a generic entity "
                        f"(update it with more details anytime)."
                    )
                else:
                    messages.append(
                        f"⚠️ **\"{to_name}\"** not found and could not be auto-created. "
                        f"Add it first, then re-link."
                    )
                    continue

            # Resolve relationship type first (needs entity type IDs from any candidate)
            _temp_from = from_candidates[0]
            _temp_to = to_candidates[0]
            rel_id, rel_was_created = _auto_ensure_rel_type(
                rel_type_name,
                _temp_from.get("entity_type_id", 1),
                _temp_to.get("entity_type_id", 1),
                instance_id,
            )
            rel_note = (
                f"📋 Registered new relationship type **\"{rel_type_name.upper()}\"**.\n"
                if rel_was_created else ""
            )

            # ── Duplicate-aware candidate selection ─────────────────────────────
            # When multiple elements share the same name (duplicates), prefer the one
            # that is NOT already connected to the target — avoid re-creating an
            # existing relationship on the wrong (already-linked) copy.
            _existing_rels = db.list_element_relationships(instance_id)
            _to_ids = {el["id"] for el in to_candidates}

            def _already_linked(from_id: int) -> bool:
                return any(
                    r["from_element_id"] == from_id and r["to_element_id"] in _to_ids
                    for r in _existing_rels
                )

            # Also check the reverse direction (to_candidates → from_candidates)
            _from_ids = {el["id"] for el in from_candidates}

            def _already_linked_reverse(to_id: int) -> bool:
                return any(
                    r["from_element_id"] in _from_ids and r["to_element_id"] == to_id
                    for r in _existing_rels
                )

            unconnected_froms = [el for el in from_candidates if not _already_linked(el["id"])]
            unconnected_tos = [el for el in to_candidates if not _already_linked_reverse(el["id"])]

            if not unconnected_froms:
                messages.append(
                    f"ℹ️ **\"{from_name}\"** → **\"{to_name}\"** via **{rel_type_name.upper()}** "
                    f"already exists — skipped."
                )
                continue

            el_from = unconnected_froms[0]
            el_to = (unconnected_tos[0] if unconnected_tos else to_candidates[0])

            sub_msgs = _smart_create_relationship(
                el_from["id"], el_to["id"], rel_id, rel_type_name,
                description or f"{el_from['name']} {rel_type_name} {el_to['name']}.",
                instance_id,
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

        # ── Bulk Link (create_element_relationship_set) ────────────────────────
        elif atype == "create_element_relationship_set":
            source_filter = action.get("source_filter", {})
            target_name = action.get("target_element", "")
            rel_type_name = action.get("relationship_type", "RELATED_TO")
            description = action.get("description", "")

            # Extract entity_type from source_filter
            src_entity_type = source_filter.get("entity_type", "")
            field_filters = {k: v for k, v in source_filter.items() if k != "entity_type"}

            if not src_entity_type:
                messages.append(
                    f"⚠️ `create_element_relationship_set` requires `entity_type` in `source_filter`."
                )
                continue

            src_type_id, _, resolved_src_type = _auto_ensure_entity_type(
                src_entity_type, entity_type_cache, instance_id
            )
            all_src_els = [e for e in db.list_elements(instance_id) if e.get("entity_type_id") == src_type_id]

            # Filter by field values (reuse helper defined in update_set block)
            def _matches_rel_filters(el: dict, filt: dict) -> bool:
                if not filt:
                    return True
                el_fields = el.get("fields") or {}

                def _field_val(fd):
                    return fd.get("value", fd) if isinstance(fd, dict) else fd

                def _is_falsy_target(expected) -> bool:
                    if isinstance(expected, dict) and "operator" in expected:
                        return not expected.get("value")
                    return not expected

                def _compare(actual, expected) -> bool:
                    if isinstance(expected, dict) and "operator" in expected:
                        op = expected["operator"]
                        target = expected.get("value")
                        try:
                            a, t = float(actual), float(target)
                            if op == "gt":  return a > t
                            if op == "gte": return a >= t
                            if op == "lt":  return a < t
                            if op == "lte": return a <= t
                            if op == "eq":  return a == t
                        except (TypeError, ValueError):
                            pass
                        a_s, t_s = str(actual).lower(), str(target).lower()
                        if op in ("eq", "contains"): return t_s in a_s
                        return False
                    return str(expected).lower() in str(actual).lower()

                for key, expected in filt.items():
                    if key == "name":
                        if not _compare(el.get("name", ""), expected):
                            return False
                    else:
                        if key in el_fields:
                            fv = _field_val(el_fields[key])
                            if _compare(fv, expected):
                                continue
                        else:
                            if _is_falsy_target(expected):
                                continue
                        any_match = any(
                            _compare(_field_val(fd), expected)
                            for fd in el_fields.values()
                        )
                        if not any_match:
                            if _is_falsy_target(expected):
                                continue
                            return False
                return True

            matched_srcs = [el for el in all_src_els if _matches_rel_filters(el, field_filters)]

            if not matched_srcs:
                filter_desc = ", ".join(f"{k}={v}" for k, v in field_filters.items()) or "all"
                messages.append(
                    f"⚠️ No **{resolved_src_type}** elements matched filters [{filter_desc}]."
                )
                continue

            # Resolve target element
            target_candidates = _resolve_elements(target_name, instance_id)
            if not target_candidates:
                target_el = _auto_create_element_for_rel(target_name, entity_type_cache, instance_id)
                if not target_el:
                    messages.append(
                        f"⚠️ Target element **\"{target_name}\"** not found and could not be auto-created."
                    )
                    continue
            else:
                target_el = target_candidates[0]

            # Ensure relationship type
            _temp_src = matched_srcs[0]
            rel_id, rel_was_created = _auto_ensure_rel_type(
                rel_type_name,
                _temp_src.get("entity_type_id", 1),
                target_el.get("entity_type_id", 1),
                instance_id,
            )
            if rel_was_created:
                messages.append(
                    f"📋 Registered new relationship type **\"{rel_type_name.upper()}\"**."
                )

            # Load all existing rels once for deduplication
            _all_rels_set = db.list_element_relationships(instance_id)
            _target_id = target_el["id"]
            _already_linked_ids = {
                r["from_element_id"]
                for r in _all_rels_set
                if r["to_element_id"] == _target_id
            }

            linked_count = 0
            skipped_count = 0
            for src_el in matched_srcs:
                if src_el["id"] in _already_linked_ids:
                    skipped_count += 1
                    continue
                desc = description or f"{src_el['name']} {rel_type_name} {target_el['name']}."
                _smart_create_relationship(src_el["id"], _target_id, rel_id, rel_type_name, desc, instance_id)
                linked_count += 1

            filter_desc = (
                ", ".join(f"{k}={v}" for k, v in field_filters.items()) or "all"
            )
            skip_note = f" ({skipped_count} already linked — skipped)" if skipped_count else ""
            messages.append(
                f"✅ Linked **{linked_count} {resolved_src_type}** element(s) "
                f"[filter: {filter_desc}] → **\"{target_el['name']}\"** "
                f"via **{rel_type_name.upper()}**{skip_note}"
            )
            result["mode"] = "create"

        # ── Unknown ────────────────────────────────────────────────────────────
        elif atype == "unknown":
            messages.append(
                f"🤷 {action.get('message', 'I did not understand that. Please rephrase.')}"
            )

    # ── Post-loop: migration detection for newly created entity types ────────────
    # After all elements are created this turn, check if existing elements in OTHER
    # entity types have fields that overlap with the new type's schema.
    if _new_et_ids_this_turn:
        for new_et_id, new_et_name in _new_et_ids_this_turn.items():
            new_type_elements = db.list_elements(instance_id, entity_type_id=new_et_id)
            schema_keys: set[str] = set()
            for el in new_type_elements:
                fields = el.get("fields") or {}
                schema_keys.update(fields.keys())
            # Only suggest migration when the schema has ≥2 meaningful fields
            if len(schema_keys) >= 2:
                candidates = db.find_elements_with_field_keys(
                    list(schema_keys), instance_id, exclude_entity_type_id=new_et_id
                )
                if candidates:
                    names_list = "\n".join(
                        f"  - \"{c['name']}\"" for c in candidates[:6]
                    )
                    fields_str = ", ".join(sorted(schema_keys))
                    messages.append(
                        f"💡 **Migration available**: {len(candidates)} existing element(s) have "
                        f"fields matching the new **{new_et_name}** schema "
                        f"(`{fields_str}`):\n{names_list}\n"
                        f"Reply **'migrate to {new_et_name}'** to extract those fields into "
                        f"proper **{new_et_name}** records linked back to their owners."
                    )

    if messages:
        result["message"] = "\n\n".join(messages)
    else:
        # No actions were produced — if the input looks like a question,
        # route it directly to the LLM answerer with the full graph context.
        _question_signals = [
            "which", "what", "who", "how", "where", "when", "list", "show me",
            "find", "are there", "tell me", "count", "?", "give me", "do we",
            "is there", "not connected", "not linked", "not attached", "not part",
            "without", "missing", "no connection", "unconnected", "disconnected",
            "orphan", "standalone", "isolated",
        ]
        is_question = any(sig in user_text.lower() for sig in _question_signals)
        if is_question:
            def _full_slice_fallback() -> dict:
                all_els = db.list_elements(instance_id)
                all_rts = db.list_relationship_types(instance_id)
                all_raw_rels = db.list_element_relationships(instance_id)
                el_name_map_fb = {e["id"]: e["name"] for e in all_els}
                rt_name_map_fb = {r["id"]: r["name"] for r in all_rts}
                return {
                    "entity_types": db.list_entity_types(instance_id),
                    "relationship_types": all_rts,
                    "elements": all_els,
                    "relationships": [
                        {
                            "from": el_name_map_fb.get(r["from_element_id"], f"id:{r['from_element_id']}"),
                            "type": rt_name_map_fb.get(r["relationship_type_id"], "UNKNOWN"),
                            "to": el_name_map_fb.get(r["to_element_id"], f"id:{r['to_element_id']}"),
                        }
                        for r in all_raw_rels
                    ],
                }
            print(f"[FALLBACK] No actions generated for question — routing to LLM answerer", flush=True)
            result["mode"] = "query"
            answer = answer_query(user_text, _full_slice_fallback())
            result["message"] = f"**Answer:** {answer}"
        else:
            result["message"] = "No actions detected."
    return result
