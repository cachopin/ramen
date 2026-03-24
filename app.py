"""
app.py — Ramen: Agentic Knowledge Graph
Streamlit UI: chat sidebar + live graph state visualizer (PyVis).
"""

import streamlit as st
import json
import pandas as pd
import networkx as nx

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
if "pending_confirmation" not in st.session_state:
    st.session_state.pending_confirmation = False


# ── Layout ─────────────────────────────────────────────────────────────────────
st.title("🍜 Ramen — Knowledge State Machine")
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
                            "Value": str(v.get("value", "") if isinstance(v, dict) else v),
                            "Business Description": (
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

def render_graph_visual(graph: dict):
    elements = graph.get("elements", [])
    el_rels = graph.get("element_relationships", [])

    if not elements:
        st.info("Add some elements and relationships to see the graph visualisation.")
        return

    G = nx.DiGraph()
    entity_map = {e["id"]: e["name"] for e in graph.get("ontology_entities", [])}
    rel_type_map = {r["id"]: r["name"] for r in graph.get("ontology_relationships", [])}

    for el in elements:
        etype = entity_map.get(el.get("entity_type_id"), "?")
        G.add_node(el["id"], label=el["name"], entity_type=etype)

    for rel in el_rels:
        rel_label = rel_type_map.get(rel.get("relationship_type_id"), "REL")
        G.add_edge(rel["from_element_id"], rel["to_element_id"], label=rel_label)

    if G.number_of_nodes() == 0:
        return

    st.subheader("🕸 Element Relationship Map")
    try:
        from pyvis.network import Network
        import tempfile, os as _os

        net = Network(
            height="440px",
            width="100%",
            directed=True,
            bgcolor="#0e1117",
            font_color="white",
        )
        net.barnes_hut()

        color_palette = [
            "#4f8ef7", "#f7a14f", "#4ff7a1",
            "#f74f8e", "#a14ff7", "#f7f74f",
        ]
        etype_colors: dict[str, str] = {}

        for node_id, data in G.nodes(data=True):
            etype = data.get("entity_type", "?")
            if etype not in etype_colors:
                etype_colors[etype] = color_palette[len(etype_colors) % len(color_palette)]
            net.add_node(
                node_id,
                label=data.get("label", str(node_id)),
                title=f"Type: {etype}",
                color=etype_colors[etype],
            )

        for src, dst, data in G.edges(data=True):
            net.add_edge(src, dst, label=data.get("label", ""))

        with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w") as f:
            net.save_graph(f.name)
            html = open(f.name).read()
            _os.unlink(f.name)

        st.components.v1.html(html, height=460, scrolling=False)

        if etype_colors:
            legend = " &nbsp; ".join(
                f"<span style='color:{c};font-weight:bold'>■</span> {t}"
                for t, c in etype_colors.items()
            )
            st.markdown(f"**Legend:** {legend}", unsafe_allow_html=True)

    except ImportError:
        st.json({n: list(G.successors(n)) for n in G.nodes()})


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

    # Status indicator for last operation
    if st.session_state.last_result:
        mode = st.session_state.last_result.get("mode", "")
        badge = _mode_badge(mode)
        if badge:
            st.caption(f"Last operation: {badge}")
        if st.session_state.last_result.get("pending_confirmation"):
            st.warning("Awaiting your confirmation — reply in the chat below.")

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
                # Pass all messages except the one just appended (that's the current input)
                history = st.session_state.messages[:-1]
                result = brain.process_input(user_input, chat_history=history)
                st.session_state.last_result = result
                st.session_state.pending_confirmation = result.get(
                    "pending_confirmation", False
                )
                reply = result.get("message", "Done.")
            except Exception as e:
                reply = f"❌ Error: {e}"
                st.session_state.last_result = None

        st.session_state.messages.append({"role": "assistant", "content": reply})
        # Invalidate graph cache after write operations
        load_graph.clear()
        st.rerun()

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_result = None
        st.rerun()


# ── Graph column ───────────────────────────────────────────────────────────────

with graph_col:
    graph = load_graph()

    # Summary metrics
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
