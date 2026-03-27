"""
app.py — Ramen: Agentic Knowledge Graph
Streamlit UI: chat sidebar + live graph state visualizer (PyVis).
"""

import streamlit as st
import json
import pandas as pd

import database as db
import brain

st.set_page_config(
    page_title="Ramen — Knowledge Graph",
    page_icon="🍜",
    layout="wide",
)

# ── Session state ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "pending_request" not in st.session_state:
    # Original user text that is awaiting confirmation
    st.session_state.pending_request = None
if "pending_actions" not in st.session_state:
    # Serialized action list planned for the pending request
    st.session_state.pending_actions = None


# ── Confirmation helpers ───────────────────────────────────────────────────────

_AFFIRMATIVE = {
    "yes", "si", "sí", "ok", "sure", "go", "proceed", "confirm", "create it",
    "create them", "do it", "yep", "yeah", "adelante", "go ahead", "correct",
    "absolutely", "affirmative", "y", "sounds good", "perfect", "great",
}
_NEGATIVE = {
    "no", "nope", "cancel", "stop", "don't", "skip", "nevermind",
    "never mind", "abort", "reject", "nah",
}


def _is_confirmation(text: str) -> bool:
    t = text.strip().lower().rstrip("!.")
    return t in _AFFIRMATIVE or any(w in t for w in _AFFIRMATIVE)


def _is_rejection(text: str) -> bool:
    t = text.strip().lower()
    return t in _NEGATIVE or any(w in t for w in _NEGATIVE)


# ── Layout ─────────────────────────────────────────────────────────────────────
logo_col, title_col = st.columns([0.2, 1], vertical_alignment="center")
with logo_col:
    import os as _os
    _logo_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "artifacts", "ramen-app", "public", "ramen_logo.png")
    if _os.path.exists(_logo_path):
        with open(_logo_path, "rb") as _f:
            st.image(_f.read(), width=100)
    else:
        st.markdown("🍜")
with title_col:
    st.title("RAMEN: Relational Agentic Memory & Emergent Network")
    st.caption("Your living, agent-managed knowledge graph. Replace loose spreadsheets for good.")

chat_col, graph_col = st.columns([1, 2], gap="large")


# ── Graph loaders ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=5)
def load_graph() -> dict:
    try:
        return db.get_full_graph()
    except Exception as e:
        st.error(f"Database connection error: {e}")
        return {
            "ontology_entities": [],
            "ontology_relationships": [],
            "elements": [],
            "element_relationships": [],
        }


# ── Ontology tab ───────────────────────────────────────────────────────────────

def render_ontology(graph: dict):
    entities = graph.get("ontology_entities", [])
    relationships = graph.get("ontology_relationships", [])

    if not entities:
        st.info("No entity types yet. Start chatting to define your ontology.")
        return

    st.subheader("Entity Types")
    for e in entities:
        with st.expander(f"📦 {e['name']}"):
            st.markdown(e.get("description", "_No description_"))

    if relationships:
        st.subheader("Relationship Types")
        entity_id_map = {e["id"]: e["name"] for e in entities}
        rows = [
            {
                "Name": r["name"],
                "From": entity_id_map.get(r.get("from_entity_type_id"), "?"),
                "To": entity_id_map.get(r.get("to_entity_type_id"), "?"),
                "Description": r.get("description", ""),
            }
            for r in relationships
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ── Elements tab ───────────────────────────────────────────────────────────────

def render_elements(graph: dict):
    elements = graph.get("elements", [])
    entity_map = {e["id"]: e["name"] for e in graph.get("ontology_entities", [])}

    if not elements:
        st.info("No elements yet. Tell me about a specific record to add.")
        return

    grouped: dict[str, list] = {}
    for el in elements:
        etype = entity_map.get(el.get("entity_type_id"), "Unknown")
        grouped.setdefault(etype, []).append(el)

    for etype_name, els in grouped.items():
        st.subheader(f"🗂 {etype_name}")
        for el in els:
            with st.expander(f"📄 {el['name']}"):
                fields = el.get("fields") or {}
                if fields:
                    rows = [
                        {
                            "Field": k,
                            "Type": (v.get("type", "text") if isinstance(v, dict) else "text"),
                            "Value": str(v.get("value", "") if isinstance(v, dict) else v),
                            "Description": (
                                v.get("description", "") if isinstance(v, dict) else ""
                            ),
                        }
                        for k, v in fields.items()
                    ]
                    st.dataframe(
                        pd.DataFrame(rows), use_container_width=True, hide_index=True
                    )
                else:
                    st.write("_No fields recorded._")


# ── Graph view tab (PyVis) ─────────────────────────────────────────────────────

_GRAPH_COLORS = [
    "#4f8ef7", "#f7a14f", "#4ff7a1",
    "#f74f8e", "#a14ff7", "#f7f74f",
    "#4ff7f7", "#f74f4f", "#b0f74f",
]


def render_graph_visual(graph: dict):
    elements = graph.get("elements", [])
    el_rels = graph.get("element_relationships", [])

    if not elements:
        st.info("Add some elements and relationships to see the graph visualisation.")
        return

    entity_map = {e["id"]: e["name"] for e in graph.get("ontology_entities", [])}
    rel_type_map = {r["id"]: r["name"] for r in graph.get("ontology_relationships", [])}
    el_name_map = {el["id"]: el["name"] for el in elements}

    # ── Element search ─────────────────────────────────────────────────────────
    search_term = st.text_input(
        "🔍 Search element",
        placeholder="Type a name to find and highlight an element…",
        key="graph_search",
    )

    # IDs of all highlighted elements (supports highlighting duplicates simultaneously)
    highlighted_ids: set[int] = set()
    selected_el = None  # single element for detail panel

    if search_term:
        term_lower = search_term.lower()
        matched = [el for el in elements if term_lower in el["name"].lower()]
        if matched:
            highlighted_ids = {el["id"] for el in matched}
            if len(matched) == 1:
                selected_el = matched[0]
            else:
                # Build disambiguated labels: include entity type and id for true duplicates
                def _el_label(el: dict) -> str:
                    etype = entity_map.get(el.get("entity_type_id"), "?")
                    return f"{el['name']}  [{etype}, id:{el['id']}]"
                labels = [_el_label(el) for el in matched]
                chosen_label = st.selectbox(
                    f"{len(matched)} matches — select one for details:",
                    labels,
                    key="graph_select",
                )
                chosen_idx = labels.index(chosen_label)
                selected_el = matched[chosen_idx]
        else:
            st.caption("No elements match that search.")

    # ── Entity type filter checkboxes ──────────────────────────────────────────
    all_etypes = sorted(set(entity_map.values()))
    if all_etypes:
        st.markdown("**Show entity types:**")
        n_cols = min(len(all_etypes), 5)
        filter_cols = st.columns(n_cols)
        active_types: set[str] = set()
        for i, etype in enumerate(all_etypes):
            with filter_cols[i % n_cols]:
                if st.checkbox(etype, value=True, key=f"et_filter_{etype}"):
                    active_types.add(etype)
    else:
        active_types = set()

    # ── Apply filters ──────────────────────────────────────────────────────────
    visible_elements = [
        el for el in elements
        if entity_map.get(el.get("entity_type_id"), "?") in active_types
    ]
    visible_ids = {el["id"] for el in visible_elements}
    visible_rels = [
        r for r in el_rels
        if r.get("from_element_id") in visible_ids
        and r.get("to_element_id") in visible_ids
    ]

    if not visible_elements:
        st.info("All entity types are hidden — select at least one above.")
        return

    # ── Build PyVis graph ──────────────────────────────────────────────────────
    st.subheader("🕸 Element Relationship Map")
    try:
        from pyvis.network import Network
        import tempfile
        import os as _os

        net = Network(
            height="460px",
            width="100%",
            directed=True,
            bgcolor="#0e1117",
            font_color="white",
        )
        net.barnes_hut()

        etype_colors: dict[str, str] = {}

        for el in visible_elements:
            etype = entity_map.get(el.get("entity_type_id"), "?")
            if etype not in etype_colors:
                etype_colors[etype] = _GRAPH_COLORS[len(etype_colors) % len(_GRAPH_COLORS)]

            is_highlighted = el["id"] in highlighted_ids
            is_selected = (selected_el is not None and el["id"] == selected_el["id"])

            # Hover tooltip: show key fields
            fields = el.get("fields") or {}
            field_lines = "\n".join(
                f"{k}: {v.get('value', v) if isinstance(v, dict) else v}"
                for k, v in list(fields.items())[:6]
            )
            title = f"Type: {etype}\n{field_lines}" if field_lines else f"Type: {etype}"

            if is_selected:
                node_color = "#ffffff"
                node_size = 35
                border_width = 5
                font_color = "#111"
                font_size = 15
            elif is_highlighted:
                node_color = "#ffe066"  # yellow highlight for other matches
                node_size = 28
                border_width = 3
                font_color = "#111"
                font_size = 13
            else:
                node_color = etype_colors[etype]
                node_size = 18
                border_width = 1
                font_color = "white"
                font_size = 12

            net.add_node(
                el["id"],
                label=el["name"],
                title=title,
                color=node_color,
                size=node_size,
                borderWidth=border_width,
                font={"color": font_color, "size": font_size},
            )

        for rel in visible_rels:
            rel_label = rel_type_map.get(rel.get("relationship_type_id"), "")
            net.add_edge(
                rel["from_element_id"],
                rel["to_element_id"],
                label=rel_label,
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w") as f:
            net.save_graph(f.name)
            html = open(f.name).read()
            _os.unlink(f.name)

        # Embed filter state + highlight state into the HTML so Streamlit's iframe
        # detects the change and re-renders when checkboxes or search changes.
        filter_fingerprint = ",".join(sorted(active_types)) + "|" + ",".join(str(i) for i in sorted(highlighted_ids))
        html = html.replace("</body>", f"<!-- ramen:{filter_fingerprint} --></body>")

        st.components.v1.html(html, height=480, scrolling=False)

        # Colour legend
        if etype_colors:
            legend_parts = [
                f"<span style='color:{c};font-weight:bold'>■</span> {t}"
                for t, c in etype_colors.items()
            ]
            st.markdown("**Legend:** " + " &nbsp;&nbsp; ".join(legend_parts),
                        unsafe_allow_html=True)

    except ImportError:
        st.json({el["name"]: [] for el in visible_elements})

    # ── Selected element detail panel ──────────────────────────────────────────
    if selected_el:
        st.markdown("---")
        etype_name = entity_map.get(selected_el.get("entity_type_id"), "?")
        st.markdown(f"### 📄 {selected_el['name']}")
        st.caption(f"Entity type: **{etype_name}**")

        detail_left, detail_right = st.columns(2)

        with detail_left:
            st.markdown("**Fields**")
            fields = selected_el.get("fields") or {}
            if fields:
                rows = [
                    {
                        "Field": k,
                        "Value": str(v.get("value", "") if isinstance(v, dict) else v),
                        "Type": v.get("type", "text") if isinstance(v, dict) else "text",
                    }
                    for k, v in fields.items()
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No fields recorded for this element.")

        with detail_right:
            st.markdown("**Relationships**")
            sel_id = selected_el["id"]
            rel_rows = []
            for rel in el_rels:
                if rel.get("from_element_id") == sel_id:
                    rel_rows.append({
                        "Dir": "→",
                        "Type": rel_type_map.get(rel.get("relationship_type_id"), "?"),
                        "Element": el_name_map.get(rel.get("to_element_id"), "?"),
                    })
                elif rel.get("to_element_id") == sel_id:
                    rel_rows.append({
                        "Dir": "←",
                        "Type": rel_type_map.get(rel.get("relationship_type_id"), "?"),
                        "Element": el_name_map.get(rel.get("from_element_id"), "?"),
                    })
            if rel_rows:
                st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No relationships for this element.")


# ── Mode badge ─────────────────────────────────────────────────────────────────

def _mode_badge(mode: str) -> str:
    badges = {
        "create":  "🟢 INSERT",
        "update":  "🔵 UPDATE",
        "merge":   "⚡ MERGE (Highlander)",
        "same_as": "🔗 SAME_AS LINKED",
        "delete":  "🗑 DELETE",
        "invert":  "🔀 RELATIONSHIP INVERTED",
        "query":   "🟡 QUERY",
        "confirm": "🟠 AWAITING CONFIRMATION",
    }
    return badges.get(mode, "")


# ── Chat column ────────────────────────────────────────────────────────────────

with chat_col:
    st.header("💬 Chat")

    if st.session_state.last_result:
        mode = st.session_state.last_result.get("mode", "")
        badge = _mode_badge(mode)
        if badge:
            st.caption(f"Last operation: {badge}")

    # Show confirmation banner when awaiting a reply
    if st.session_state.pending_request:
        st.warning(
            "⏳ **Awaiting your confirmation** — reply **yes** to proceed or **no** to cancel.",
            icon="🤔",
        )

    chat_container = st.container(height=480)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_input = st.chat_input(
        "Describe an entity, record, relationship, or ask a question…"
    )

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("Ramen is thinking…"):
            try:
                history = st.session_state.messages[:-1]

                # ── Confirmation / rejection of pending request ────────────────
                if st.session_state.pending_request and st.session_state.pending_actions:
                    if _is_confirmation(user_input):
                        # Execute the stored pending plan
                        result = brain.process_input(
                            st.session_state.pending_request,
                            chat_history=history,
                            confirmed=True,
                            pending_actions=st.session_state.pending_actions,
                        )
                        st.session_state.pending_request = None
                        st.session_state.pending_actions = None

                    elif _is_rejection(user_input):
                        result = {
                            "mode": "create",
                            "message": "✅ Cancelled — nothing was created.",
                            "pending_confirmation": False,
                            "planned_actions": None,
                        }
                        st.session_state.pending_request = None
                        st.session_state.pending_actions = None

                    else:
                        # User sent a completely new message — clear pending and process fresh
                        st.session_state.pending_request = None
                        st.session_state.pending_actions = None
                        result = brain.process_input(user_input, chat_history=history)

                else:
                    # Normal path
                    result = brain.process_input(user_input, chat_history=history)

                # ── Store pending state if confirmation needed ──────────────────
                if result.get("pending_confirmation"):
                    st.session_state.pending_request = user_input
                    st.session_state.pending_actions = result.get("planned_actions")

                st.session_state.last_result = result
                reply = result.get("message", "Done.")

            except Exception as e:
                reply = f"❌ Error: {e}"
                st.session_state.last_result = None

        st.session_state.messages.append({"role": "assistant", "content": reply})
        load_graph.clear()
        st.rerun()

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_result = None
        st.session_state.pending_request = None
        st.session_state.pending_actions = None
        st.rerun()


# ── Graph column ───────────────────────────────────────────────────────────────

with graph_col:
    graph = load_graph()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Entity Types", len(graph.get("ontology_entities", [])))
    m2.metric("Rel Types", len(graph.get("ontology_relationships", [])))
    m3.metric("Elements", len(graph.get("elements", [])))
    m4.metric("Relationships", len(graph.get("element_relationships", [])))

    tab_ontology, tab_elements, tab_visual, tab_raw = st.tabs(
        ["🏗 Ontology", "📄 Elements", "🕸 Graph View", "🔍 Raw JSON"]
    )

    with tab_ontology:
        render_ontology(graph)

    with tab_elements:
        render_elements(graph)

    with tab_visual:
        render_graph_visual(graph)

    with tab_raw:
        st.json(graph)
