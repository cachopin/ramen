# Ramen: Knowledge Graph Architecture & Functional Overview

## Executive Summary

Ramen is a **Self-Structuring Knowledge Graph Engine** that builds and queries business knowledge without requiring upfront schema definition. It uses an **Inference-First architecture** where the system learns schema from user input, automatically reconciles duplicates using semantic embeddings, and resolves user requests through a two-stage pipeline: **Planning (LLM) + Execution (Deterministic Rules)**.

---

## Core Philosophy: Inference-First, Never Block

**The Golden Rule:** The system never rejects input because a type, field, or relationship is unknown. Instead, it infers and creates the schema as needed.

This means:
- "Add a hotel" → Creates Hotel entity type if it doesn't exist
- "Link it to Hotels Division" → Finds or creates the link
- "Set the star rating to 5" → Creates a typed field (number) automatically
- No upfront configuration. No schema design phase. Pure emergent structure.

---

## The Architecture: Three Layers

### Layer 1: The User Interface (Streamlit Frontend)

**Purpose:** Conversational entry point and graph visualization

**Components:**
1. **Chat Interface** — User types natural language requests or questions
2. **Graph Visualization (PyVis)** — Interactive network diagram showing:
   - Nodes = elements (hotels, people, divisions, etc.)
   - Edges = relationships (PART_OF, EMPLOYS, LOCATED_IN, etc.)
   - Color-coded by entity type
   - Search highlighting (including duplicate element visibility)
3. **Ontology Browser** — Displays entity types, relationship types, fields, and schema
4. **Element Editor** — View/edit element details including fields and relationships

**Request Flow Inbound:**
- User text → Sent to Planning/Execution engine (Layer 2)
- Response → Displayed as message + graph automatically updates

---

### Layer 2: The Reasoning Engine (Planning + Execution)

This is where user intent becomes graph mutations and query results.

#### **Stage 2A: Planning (LLM-powered)**

**Component:** `parse_intent()` — GPT-4o via LLamaIndex

**What it receives:**
- User's natural language request
- **Semantic Context:** Top 1-3 entity types + 60 semantically relevant element names (using embedding search)
- **Conversation History:** Last 10 chat turns for pronoun/context resolution
- **System Prompt:** 370+ lines of directives teaching GPT-4o the action vocabulary

**What it generates:**
A JSON action plan, for example:
```
[
  { "type": "create_entity_type", "name": "Hotel" },
  { "type": "create_element", "name": "Grand Lisboa", "entity_type": "Hotel", 
    "fields": {"city": {"value": "Lisbon", "type": "text"}, "stars": {"value": 5, "type": "number"}} },
  { "type": "create_element_relationship", "from_element": "Grand Lisboa", "to_element": "Hotels Division", "relationship_type": "PART_OF" }
]
```

**Action Types Understood:**
- **Mutations:** `create_entity_type`, `create_relationship_type`, `create_element`, `update_element`, `create_element_relationship`, `delete_element`, `delete_relationship`, `invert_relationship`
- **Reconciliation:** `merge_elements`, `merge_two_elements`, `find_duplicates`, `link_same_as`
- **Queries:** `query` (with structured plan steps)

---

#### **Stage 2B: Execution (Deterministic, Rule-based)**

**Component:** `process_input()` + `execute_query_plan()` — Pure Python business logic

The executor processes each action through **three concurrent subsystems:**

---

### Subsystem A: Semantic Matching (Never loses data, always smart about duplicates)

**Purpose:** When the planner says "create Hotel" or "create element 'Cristobal Cuevas'", the executor ensures no silent loss of information and intelligent deduplication.

#### **Entity Type Matching**
When planner says: `create_entity_type "Person"`

**Matching rules (in order):**
1. **Cache check** — Does "Person" exist in local memory? → Reuse it
2. **Semantic search** — Embed "Person", search pgvector in Supabase
   - Similarity ≥ 0.72 → Reuse existing type (e.g., "Individual" is close enough)
   - Similarity 0.50–0.71 → Mark as "new" but ask user for confirmation (only if graph has ≥2 existing types)
   - Similarity < 0.50 → Create as truly new, show system it's novel
3. **Auto-describe** — If creating new, call LLM once to write a 1-sentence description

**Result:** Smart reuse (no accidental duplication), but also proper deduplication of similar-but-distinct concepts.

---

#### **Element Matching**
When planner says: `create_element "Cristobal Cuevas", entity_type="Person"`

**Matching rules (in order):**
1. **Name search** — Fast ILIKE query for exact/partial name match
2. **Embedding search** — Embed element name, search pgvector within the Person entity type (not globally)
   - Similarity ≥ 0.85 → **UPDATE mode** — Merge fields (non-destructive: add new fields, don't overwrite)
   - Similarity 0.70–0.84 → **INSERT mode** — Create new, but user sees "found 78% similar: Christopher Martinez"
   - Similarity < 0.70 → **INSERT mode** — Definitely new

**Key Safeguard — Deep Field Merge:**
When updating an existing element:
```
existing = {name: "Cristobal", fields: {role: "Manager", email: "...@company.com"}}
incoming = {name: "Cristobal Cuevas", fields: {office: "Madrid", role: "General Manager"}}

merged = {role: "General Manager", email: "...@company.com", office: "Madrid"}
         ↑ replaced with new value   ↑ preserved                  ↑ added new
```
**Rule:** Never erase existing data, only add or upgrade.

---

### Subsystem B: Typed Field Management

**Purpose:** Automatically infer field types and enrich elements with structured metadata.

#### **Field Type Inference**
When a new field is added:
```
"5 stars" → type: "number"
"2026-03-27" → type: "date" (ISO format check)
"Active" → type: "boolean"
"Manager" → type: "text"
```

#### **Field Description Generation**
Call LLM once per new field with context:
```
Input: Element="Cristobal Cuevas", Type="Person", Field="role", Value="General Manager"
Output: "The position or responsibility held by Cristobal Cuevas in the organization."
```

#### **Schema Registration**
After creating/updating an element:
```
emit: update_entity_schema
      entity_type: "Person"
      new_fields: {role: {type: "text"}, email: {type: "text"}, office: {type: "text"}}
```
This registers which fields are "legal" on Person, enabling filtered queries later.

---

### Subsystem C: Duplicate Detection & Smart Reconciliation

**Purpose:** Help users identify and merge true duplicates without losing relationships.

#### **Duplicate Finding**
When user says: "Find duplicate hotels"

**Process:**
1. Get all elements of type "Hotel"
2. For each, embed the name and search within Hotel type with 0.82 similarity threshold
3. Return pairs (e.g., "Ilunion Auditori" ↔ "Ilunion Auditori" at 99% similar)
4. Show field overlap: which fields are shared, which are unique to each
5. Suggest merge: "merge Ilunion Auditori with Ilunion Auditori"

#### **Smart Merge (Highlander Pattern)**
When user says: "Merge Ilunion Auditori with Auditori Barcelona"

**Process:**
1. Resolve both names to element IDs (handling true duplicates: if "Ilunion Auditori" has 2 copies, prefer the older one by ID)
2. Deep-merge fields (oldest element is survivor)
3. **Retarget relationships:** Any edge pointing TO or FROM the deleted element now points TO/FROM the survivor
4. Delete the duplicate record
5. Result: All relationships preserved, no orphaned edges

**Safety Check:** If both elements are already linked to the same target, skip to prevent duplicate edges.

---

### Subsystem D: Query Resolution (Structured + LLM Fallback)

**Purpose:** Answer user questions about the graph.

#### **Query Flow**

**1. Planner generates a structured plan:**
```json
{
  "type": "query",
  "question": "Which hotels are not part of the Hotels Division?",
  "plan": [
    {"step": 1, "operation": "FILTER_ELEMENTS", "entity_type": "Hotel", "conditions": []},
    {"step": 2, "operation": "FILTER_UNCONNECTED", "anchor_element": "Hotels Division", "direction": "to"},
    {"step": 3, "operation": "ANSWER", "format": "List of unconnected hotels"}
  ]
}
```

**2. Executor processes the plan:**
- **FILTER_ELEMENTS** — Find all hotels
- **TRAVERSE_RELATIONSHIPS** — Walk graph edges (incoming/outgoing/any)
- **FILTER_UNCONNECTED** — Remove elements that ARE connected, keep only orphans
- **CALCULATE** — Aggregations (SUM, COUNT, AVERAGE, MIN, MAX)
- **ANSWER** — Format results

**3. Results:**
- If results exist → Return them
- If 0 results from FILTER_UNCONNECTED → Return "All elements are already connected"
- If 0 results from other queries → Fall back to LLM with full graph context

**4. LLM Fallback:**
If planner fails (generates no actions) BUT user input looks like a question (contains "which", "what", "not connected", etc.):
→ Route directly to LLM answerer with full graph data (entities, relationships, elements)
→ LLM answers conversationally using the data

**Result:** No "I don't understand" — even poorly-phrased questions get attempts to answer.

---

### Layer 3: The Persistence Layer (Supabase PostgreSQL + Vectors)

**Database Schema:**
- `ontology_entities` — Entity types (Hotel, Person, Division, etc.)
- `ontology_relationships` — Relationship types (PART_OF, EMPLOYS, etc.)
- `elements` — Individual records (Cristobal Cuevas, Grand Lisboa, etc.)
- `element_relationships` — Edges in the graph
- **All tables have `embedding` columns** using pgvector for semantic search

**Key RPC Functions:**
- `match_entity_types(query_embedding, threshold, count)` — Find similar entity types
- `match_elements_within_entity(query_embedding, entity_type_id, threshold, count)` — Find similar elements within a type
- `match_elements_global(query_embedding, threshold, count)` — Find similar elements anywhere

**Idempotency Safeguards:**
- Relationship creation checks if exact edge (from_id, to_id, rel_type_id) exists before inserting
- Prevents accidental duplicate edges from any code path

---

## Request Resolution Logic: Full Flow Example

### Scenario: "Connect all unconnected hotels to Hotels Division"

**Step 1: User message**
```
"Find all hotels not part of the Hotels Division and connect them."
```

**Step 2: Planning**
LLM receives:
- Recent entity types: Hotel, Division, Location, ...
- Recent elements: Ilunion Romareda (Hotel), Ilunion Auditori (Hotel), Hotels Division (Division), ...
- System directives for FILTER_UNCONNECTED queries

LLM outputs:
```json
[
  {
    "type": "query",
    "question": "Find hotels not part of Hotels Division",
    "plan": [
      {"step": 1, "operation": "FILTER_ELEMENTS", "entity_type": "Hotel"},
      {"step": 2, "operation": "FILTER_UNCONNECTED", "anchor_element": "Hotels Division", "direction": "to"},
      {"step": 3, "operation": "ANSWER"}
    ]
  }
]
```

**Step 3: Execution of query action**
- FILTER_ELEMENTS → [Ilunion Romareda, Ilunion Auditori, Ilunion Barcelona, Atrium, ...] (9 hotels)
- FILTER_UNCONNECTED → Remove any that already have PART_OF edge to Hotels Division
- Result: [Ilunion Romareda, Ilunion Auditori, ...] (unconnected ones)
- Answer: "Found 9 unconnected hotels"

**Display:** Graph updates, search shows unconnected elements highlighted

---

**Step 4: User says "Connect them"**

**Step 5: Planning**
LLM remembers last query result context, generates:
```json
[
  {"type": "create_element_relationship", "from_element": "Ilunion Romareda", "to_element": "Hotels Division", "relationship_type": "PART_OF"},
  {"type": "create_element_relationship", "from_element": "Ilunion Auditori", "to_element": "Hotels Division", "relationship_type": "PART_OF"},
  ...
]
```

**Step 6: Execution — Duplicate-Aware Resolution**

For "Ilunion Romareda":
1. Resolve name → Find all elements matching "Ilunion Romareda" (there are 2: one connected, one not)
2. Check which is already linked to Hotels Division → The one with id=42 is already connected
3. Filter out the connected one → Use id=87 (unconnected copy)
4. Create PART_OF(87 → Hotels Division)
5. Idempotency check at DB level → If edge exists, return existing record (no duplicate)
6. Result: ✅ "Ilunion Romareda (id:87) → Hotels Division via PART_OF"

Repeat for all 9 hotels → 9 successful connections to the right (unconnected) elements.

---

## Key Capabilities Matrix

| Capability | How It Works | Result |
|---|---|---|
| **Auto-schema** | Infer entity & field types from user input | Never needs schema design upfront |
| **Semantic matching** | Embed names/text, compare with pgvector | Smart reuse of similar types/elements |
| **Duplicate detection** | Cross-search elements within entity type at 0.82 similarity | Identify true duplicates with field overlap |
| **Safe merging** | Deep merge fields, retarget edges, delete duplicate | Consolidate duplicates without data loss |
| **Contextual search** | Embed user query, find relevant types/elements | Feed planner with on-topic context |
| **Structured queries** | Plan-based execution (FILTER → TRAVERSE → CALCULATE → ANSWER) | Deterministic, traceable query resolution |
| **LLM fallback** | If no actions generated but input is a question, route to LLM with full graph | Handle unusual phrasings gracefully |
| **Relationship deduplication** | Check for existing edge before create | Prevent accidental duplicate edges |
| **Pronoun resolution** | Keep last 10 chat turns for context | "Connect them" resolves to previous results |
| **Graph visualization** | Real-time PyVis rendering with filter state | See structure, search, highlight duplicates |

---

## Error Handling & Safety

| Issue | Prevention | Remedy |
|---|---|---|
| Semantic similarity border cases | Confirmation required if similarity 0.50–0.72 and ≥2 types exist | User explicitly approves new types |
| Accidental overwrites | Non-destructive merge (add fields, never erase) | All data is additive |
| Duplicate relationships | DB-level idempotency (check before insert) | Silent de-duplication at DB layer |
| Unconnected duplicates | Duplicate-aware element selection (prefer unconnected copy) | "Connect" action targets the right element |
| Lost relationships on merge | Retarget edges before deleting duplicate | No orphaned edges |
| Unrecognized questions | Question signal detection + LLM fallback | Even unusual questions get answered |

---

## For Product Managers: What Ramen Can Do

### User Can Ask For:

1. **Create schema on-the-fly**
   - "Add a Hotel type" → Created
   - "Add a Person type" → Created
   - System handles field types automatically

2. **Manage elements**
   - "Add Grand Lisboa hotel in Lisbon, 5-star, capacity 200"
   - "Update Cristobal's role to VP"
   - "Delete this duplicate"

3. **Build relationships**
   - "Link Grand Lisboa to Hotels Division"
   - "Cristobal reports to Carmen"
   - "Change their relationship from MANAGES to ADVISES"

4. **Detect and merge duplicates**
   - "Find duplicate hotels"
   - "Show me which people appear twice"
   - "Merge these two records"

5. **Query the graph**
   - "Which hotels are not part of the division?"
   - "Show all people in the Madrid office"
   - "How many certified hotels do we have?"
   - "What is the total capacity across all hotels?"

6. **Explore relationships**
   - "What's the connection between Cristobal and Hotels Division?"
   - "Show me all hotels connected to the division"
   - "Who manages the Barcelona hotel?"

### Ramen Handles Automatically:

- Type reuse when semantically similar (0.72+ match)
- Field type inference (text, number, date, boolean)
- Duplicate detection via embedding similarity
- Smart merging without data loss
- Retargeting edges on merge
- Relationship deduplication
- Contextual search for relevant types/elements
- Pronoun resolution across chat turns

### System Won't Do (By Design):

- Block requests because schema is missing (it creates it)
- Lose data on update (merge only adds)
- Create duplicate edges
- Connect the wrong copy of a duplicate element
- Silently fail on unusual questions (falls back to LLM)

---

## Architectural Strengths

1. **Inference-First** — No schema lockdown, only grows
2. **Semantic Intelligence** — Embeddings guide matching, deduplication, search
3. **Deterministic Execution** — Once a plan is made, rules (not LLM) execute it reliably
4. **Conversation-Aware** — History context for pronoun resolution and continuation
5. **Duplicate-Smart** — Detects duplicates, merges safely, connects the right copy
6. **Graceful Degradation** — Falls back to LLM Q&A if structured query fails
7. **Visual Feedback** — Real-time graph with search, filter, and highlighting
8. **No Silent Failures** — Every request gets an answer, even if unusual

---

## Architectural Constraints

- Query complexity capped by structured plan (5–6 steps max)
- Semantic threshold tuning required for domain-specific similarity (0.72 for types, 0.85 for update mode, 0.82 for duplicates)
- Embedding quality depends on OpenAI embeddings and context provided to planner
- Relationship retargeting assumes PART_OF-like hierarchies (handles properly; ownership/many-to-many also supported)
- No support for temporal versioning (single "current" state)
- Graph traversal is BFS, not DFS (breadth-first only)

---

## Summary for System Prompts

**Ramen is a zero-schema knowledge graph that learns its structure from user input.** It combines LLM-powered planning (what to do) with deterministic rule-based execution (how to do it reliably). The system is duplicate-aware, semantically intelligent, and never loses data. It resolves user requests through a pipeline: **Understand Intent → Validate Types → Match/Merge Semantically → Execute Deterministically → Visualize Results.**

When given a user request, Ramen:
1. Understands natural language via GPT-4o planning
2. Matches elements/types against existing data using embeddings (0.72+ similarity = reuse, < 0.50 = new)
3. Detects and safely merges duplicates (retargets edges, preserves all relationships)
4. Resolves queries via structured plans with fallback to LLM
5. Ensures no duplicate relationships or data loss
6. Handles pronoun reference via conversation history
7. Returns both structured data and conversational answers

**Key strength:** Handles the messy real world (duplicates, unknown types, complex queries, ambiguous requests) without blocking or failing silently.
