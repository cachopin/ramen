"""
app.py — Ramen: Agentic Knowledge Graph
Streamlit UI with chat sidebar and live graph state visualizer.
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

# ── Session state init ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ── Layout ─────────────────────────────────────────────────────────────────────
st.title("🍜 Ramen — Knowledge State Machine")
st.caption("Replace your loose spreadsheets with a living, agent-managed knowledge graph.")

chat_col, graph_col = st.columns([1, 2], gap="large")


# ── Graph state helpers ────────────────────────────────────────────────────────

def load_graph():
    try:
        return db.get_full_graph()
    except Exception as e:
        st.error(f"Database error: {e}")
        return {"ontology_entities": [], "ontology_relationships": [], "elements": [], "element_relationships": []}


def render_ontology(graph: dict):
    entities = graph.get("ontology_entities", [])
    relationships = graph.get("ontology_relationships", [])

    if not entities:
        st.info("No entity types defined yet. Start chatting to build your ontology.")
        return

    st.subheader("Entity Types")
    for e in entities:
        with st.expander(f"📦 {e['name']}"):
            st.write(e.get("description", "_No description_"))

    if relationships:
        st.subheader("Relationship Types")
        rel_rows = []
        entity_id_map = {e["id"]: e["name"] for e in entities}
        for r in relationships:
            rel_rows.append({
                "Name": r["name"],
                "From": entity_id_map.get(r.get("from_entity_type_id"), "?"),
                "To": entity_id_map.get(r.get("to_entity_type_id"), "?"),
                "Description": r.get("description", ""),
            })
        st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True)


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
                            "Business Description": v.get("description", "") if isinstance(v, dict) else "",
                        }
                        for k, v in fields.items()
                    ]
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.write("_No fields recorded._")


def render_graph_visual(graph: dict):
    elements = graph.get("elements", [])
    el_rels = graph.get("element_relationships", [])

    if not elements:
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
        import tempfile, os

        net = Network(height="420px", width="100%", directed=True, bgcolor="#0e1117", font_color="white")
        net.barnes_hut()

        color_palette = ["#4f8ef7", "#f7a14f", "#4ff7a1", "#f74f8e", "#a14ff7", "#f7f74f"]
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
            os.unlink(f.name)

        st.components.v1.html(html, height=440, scrolling=False)

        if etype_colors:
            legend_items = " &nbsp; ".join(
                f"<span style='color:{c};font-weight:bold'>■</span> {t}"
                for t, c in etype_colors.items()
            )
            st.markdown(f"**Legend:** {legend_items}", unsafe_allow_html=True)

    except ImportError:
        adj = {n: list(G.successors(n)) for n in G.nodes()}
        st.json(adj)


# ── Chat sidebar ───────────────────────────────────────────────────────────────

with chat_col:
    st.header("💬 Chat")

    chat_container = st.container(height=500)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_input = st.chat_input("Describe an entity, element, relationship, or ask a question…")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("Ramen is thinking…"):
            try:
                result = brain.process_input(user_input)
                st.session_state.last_result = result
                reply = result.get("message", "Done.")
            except Exception as e:
                reply = f"❌ Error: {e}"

        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main graph area ────────────────────────────────────────────────────────────

with graph_col:
    graph = load_graph()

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
