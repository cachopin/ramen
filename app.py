# Copyright (C) 2026 Alejandro Fernandez Rodriguez
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
app.py — RAMEN: Relational Agentic Memory & Emergent Network
Decision Cockpit — The Excel-Killer Interface
"""

import streamlit as st
import json
import pandas as pd
from datetime import datetime
import os as _os

import database as db
import brain

st.set_page_config(
    page_title="RAMEN — Knowledge Graph",
    page_icon="🍜",
    layout="wide",
)

# ── Session state ───────────────────────────────────────────────────────────────
_DEFAULT_INSTANCE_ID   = "00000000-0000-0000-0000-000000000001"
_DEFAULT_INSTANCE_NAME = "default"

_SS_DEFAULTS = {
    "messages": [],
    "last_result": None,
    "pending_request": None,
    "pending_actions": None,
    "active_element_id": None,
    "nav_override": False,      # True when Navigate button was just clicked
    "audit_log": [],
    "reg_selected_types": [],   # list of entity type names currently checked
    "active_instance_id":   _DEFAULT_INSTANCE_ID,
    "active_instance_name": _DEFAULT_INSTANCE_NAME,
}
for _k, _v in _SS_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Restore last-used instance from URL param (?kb=<uuid>) ──────────────────────
# Only runs on a fresh session (active_instance_id is still the hardcoded default).
# On reload/refresh the browser preserves the URL, so the user lands on their last KB.
_kb_param = st.query_params.get("kb")
if (
    _kb_param
    and st.session_state.active_instance_id == _DEFAULT_INSTANCE_ID
    and _kb_param != _DEFAULT_INSTANCE_ID
):
    try:
        _kb_all = db.list_instances()
        _kb_match = next((i for i in _kb_all if i["id"] == _kb_param), None)
        if _kb_match:
            st.session_state.active_instance_id   = _kb_match["id"]
            st.session_state.active_instance_name = _kb_match["name"]
    except Exception:
        pass  # silently fall back to default

# ── Instance-change detection ───────────────────────────────────────────────────
# Must run BEFORE any filter widget renders so all multiselects start clean.
_current_iid = st.session_state.active_instance_id
if st.session_state.get("_last_seen_iid") != _current_iid:
    st.session_state["_last_seen_iid"] = _current_iid
    for _fkey in (
        "reg_type_ms",       # Registry entity-type multiselect
        "_reg_sticky",       # Shadow key for reg_type_ms
        "graph_et_filter",   # Full-graph entity-type filter
        "ont_type_ms",       # Ontology entity-type multiselect
        "reg_search",        # Registry text search
        "inline_graph_search",
        "focus_search",
        "graph_focus_pick",
        "_pending_type_add",
    ):
        st.session_state.pop(_fkey, None)

# ── Graph node-click navigation via query param ─────────────────────────────────
# pyvis injects ?ramen_node=<id> into the parent URL when a node is clicked.
# We consume it here, set active_element_id + nav_override, and let the render
# update the entity-type filter once the graph data is loaded.
_qp_node = st.query_params.get("ramen_node")
if _qp_node:
    try:
        _nav_el_id = int(_qp_node)
        st.session_state.active_element_id = _nav_el_id
        st.session_state.nav_override = True
        st.session_state["_pending_nav_id"] = _nav_el_id   # filter update deferred
    except (ValueError, TypeError):
        pass
    st.query_params.clear()

# ── Confirmation helpers ────────────────────────────────────────────────────────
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


# ── Data loader ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=5)
def load_graph(instance_id: str) -> dict:
    try:
        return db.get_full_graph(instance_id)
    except Exception as e:
        st.error(f"Database connection error: {e}")
        return {
            "ontology_entities": [],
            "ontology_relationships": [],
            "elements": [],
            "element_relationships": [],
        }


# ── Audit log ───────────────────────────────────────────────────────────────────
_MODE_ICON = {
    "create": "⚡", "update": "⚡", "set": "⚡",
    "merge": "🤝", "same_as": "🔗",
    "delete": "🗑", "invert": "🔀",
    "query": "🔍", "confirm": "🟠",
    "ontology": "🧠",
}
_MODE_LABEL = {
    "create": "Mutation", "update": "Update", "set": "Bulk Update",
    "merge": "Merge", "same_as": "Link",
    "delete": "Delete", "invert": "Invert",
    "query": "Query", "confirm": "Pending",
    "ontology": "Ontology",
}


def _append_audit(user_text: str, result: dict):
    mode = result.get("mode", "create")
    message = result.get("message", "")
    summary = message.replace("**", "").replace("*", "").replace("`", "")
    summary = " ".join(summary.split())[:240]
    st.session_state.audit_log.insert(0, {
        "ts": datetime.now().strftime("%H:%M:%S"),
        "user": user_text[:80],
        "icon": _MODE_ICON.get(mode, "⚡"),
        "label": _MODE_LABEL.get(mode, "Action"),
        "summary": summary,
        "mode": mode,
    })
    st.session_state.audit_log = st.session_state.audit_log[:100]


# ── Graph colours ───────────────────────────────────────────────────────────────
_GRAPH_COLORS = [
    "#4f8ef7", "#f7a14f", "#4ff7a1", "#f74f8e",
    "#a14ff7", "#f7f74f", "#4ff7f7", "#f74f4f", "#b0f74f",
]


# ══════════════════════════════════════════════════════════════════════════════
# 1. SMART REGISTRY
# ══════════════════════════════════════════════════════════════════════════════

def _build_registry_df(elements: list[dict], entity_map: dict) -> pd.DataFrame:
    all_keys: set[str] = set()
    for el in elements:
        all_keys.update((el.get("fields") or {}).keys())
    rows = []
    for el in elements:
        fields = el.get("fields") or {}
        row: dict = {"__id": el["id"], "Name": el["name"], "Type": entity_map.get(el.get("entity_type_id"), "?")}
        for k in sorted(all_keys):
            v = fields.get(k)
            if v is None:
                row[k] = ""
            elif isinstance(v, dict):
                val = v.get("value", "")
                row[k] = str(val) if val is not None else ""
            else:
                row[k] = str(v)
        rows.append(row)
    return pd.DataFrame(rows)


def _render_element_fields_inline(el: dict):
    """Compact field display used inside sidecar neighbor expanders."""
    fields = el.get("fields") or {}
    if not fields:
        st.caption("_No fields recorded._")
        return
    for k, v in fields.items():
        if isinstance(v, dict):
            val   = v.get("value", "")
            ftype = v.get("type", "text")
            fdesc = v.get("description", "")
            st.markdown(
                f"<div style='margin-bottom:4px'><code>{k}</code> "
                f"<span style='color:#666;font-size:0.78rem'>{ftype}</span>"
                f" &nbsp;<b>{val}</b>"
                + (f"<br><span style='color:#999;font-size:0.75rem;font-style:italic'>{fdesc}</span>" if fdesc else "")
                + "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(f"<code>{k}</code>: **{v}**", unsafe_allow_html=True)


def render_sidecar(element: dict, graph: dict):
    el_rels = graph.get("element_relationships", [])
    all_els = graph.get("elements", [])
    entity_map = {e["id"]: e["name"] for e in graph.get("ontology_entities", [])}
    rel_type_map = {r["id"]: r["name"] for r in graph.get("ontology_relationships", [])}
    el_name_map = {el["id"]: el["name"] for el in all_els}

    sel_id = element["id"]
    etype_name = entity_map.get(element.get("entity_type_id"), "?")

    st.markdown(
        f"<div style='background:#1a1d2e;border-radius:8px;padding:12px 16px;margin-bottom:8px'>"
        f"<span style='font-size:1.1rem;font-weight:700'>📄 {element['name']}</span>"
        f"&nbsp;&nbsp;<span style='color:#888;font-size:0.85rem'>{etype_name} · id:{sel_id}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    sc_fields, sc_rels, sc_link = st.tabs(["Fields", "↕ Relations", "＋ Quick Link"])

    with sc_fields:
        fields = element.get("fields") or {}
        if fields:
            for k, v in fields.items():
                if isinstance(v, dict):
                    val = v.get("value", "")
                    ftype = v.get("type", "text")
                    fdesc = v.get("description", "")
                    inferred_style = "color:#aaa;font-style:italic" if fdesc else ""
                    st.markdown(
                        f"<div style='margin-bottom:6px'>"
                        f"<code>{k}</code> <span style='color:#666;font-size:0.8rem'>{ftype}</span>"
                        f" &nbsp; <b>{val}</b>"
                        + (f"<br><span style='{inferred_style};font-size:0.78rem'>{fdesc}</span>" if fdesc else "")
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f"<code>{k}</code>: **{v}**", unsafe_allow_html=True)
        else:
            st.info("No fields recorded.")

    outbound = [r for r in el_rels if r.get("from_element_id") == sel_id]
    inbound  = [r for r in el_rels if r.get("to_element_id")   == sel_id]
    el_by_id = {el["id"]: el for el in all_els}

    with sc_rels:
        if not outbound and not inbound:
            st.info("No relationships recorded for this element.")
        else:
            # Build a unified list: outbound first, then inbound
            # Each entry: (direction, rt, nb_id, nb_el, nb_name, etype_label, ukey, raw_rel)
            rel_entries = []
            for i, r in enumerate(outbound):
                nb_id    = r.get("to_element_id")
                nb_el    = el_by_id.get(nb_id)
                nb_name  = el_name_map.get(nb_id, "?")
                rt       = rel_type_map.get(r.get("relationship_type_id"), "RELATED_TO")
                to_etype = entity_map.get(nb_el.get("entity_type_id") if nb_el else None, "")
                rel_entries.append(("out", rt, nb_id, nb_el, nb_name, to_etype, f"out_{sel_id}_{nb_id}_{i}", r))
            for i, r in enumerate(inbound):
                nb_id    = r.get("from_element_id")
                nb_el    = el_by_id.get(nb_id)
                nb_name  = el_name_map.get(nb_id, "?")
                rt       = rel_type_map.get(r.get("relationship_type_id"), "RELATED_TO")
                fr_etype = entity_map.get(nb_el.get("entity_type_id") if nb_el else None, "")
                rel_entries.append(("in", rt, nb_id, nb_el, nb_name, fr_etype, f"in_{sel_id}_{nb_id}_{i}", r))

            for direction, rt, nb_id, nb_el, nb_name, etype_label, ukey, raw_rel in rel_entries:
                if direction == "out":
                    badge_html = (
                        "<span style='background:#1a3a5c;color:#4f9ef7;border-radius:4px;"
                        "padding:1px 7px;font-size:0.75rem;font-weight:700;margin-right:6px'>↗ OUT</span>"
                    )
                    exp_label = f"→ {rt} → **{nb_name}** _{etype_label}_"
                else:
                    badge_html = (
                        "<span style='background:#3a1a1a;color:#f77a4f;border-radius:4px;"
                        "padding:1px 7px;font-size:0.75rem;font-weight:700;margin-right:6px'>↙ IN</span>"
                    )
                    exp_label = f"**{nb_name}** _{etype_label}_ → {rt} →"

                hdr_left, hdr_right = st.columns([0.85, 0.15])
                with hdr_left:
                    st.markdown(badge_html, unsafe_allow_html=True)
                with hdr_right:
                    # Inline remove button — deletes this specific relationship
                    _from_id = raw_rel.get("from_element_id")
                    _to_id   = raw_rel.get("to_element_id")
                    _rt_id   = raw_rel.get("relationship_type_id")
                    if st.button("🗑", key=f"rm_{ukey}", help=f"Remove this {rt} link", use_container_width=True):
                        try:
                            db.delete_relationship(_from_id, _to_id, _rt_id)
                            load_graph.clear()
                            st.rerun()
                        except Exception as _e:
                            st.error(f"❌ {_e}")

                with st.expander(exp_label, expanded=False):
                    if nb_el:
                        _render_element_fields_inline(nb_el)
                        if st.button(
                            f"Navigate to {nb_name} →",
                            key=f"nav_{ukey}",
                            use_container_width=True,
                        ):
                            st.session_state.active_element_id = nb_id
                            st.session_state.nav_override = True
                            st.rerun()
                    else:
                        st.caption("Element not found.")

    with sc_link:
        st.markdown("**Quick-link this element to another node**")
        other_els  = [el for el in all_els if el["id"] != sel_id]
        rt_options = [rt["name"] for rt in graph.get("ontology_relationships", [])] or ["RELATED_TO"]

        if not other_els:
            st.info("No other elements to link to yet.")
        else:
            ql_col1, ql_col2 = st.columns(2)
            with ql_col1:
                target_name = st.selectbox("Link to", [el["name"] for el in other_els], key=f"ql_t_{sel_id}")
            with ql_col2:
                rt_name = st.selectbox("via Relationship", rt_options, key=f"ql_r_{sel_id}")

            direction = st.radio("Direction", ["→ (this → target)", "← (target → this)"],
                                 horizontal=True, key=f"ql_dir_{sel_id}")
            if st.button("＋ Create Link", key=f"ql_btn_{sel_id}", use_container_width=True):
                with st.spinner("Creating link…"):
                    try:
                        _iid = st.session_state.active_instance_id

                        # Resolve target element by name — exact lookup, no AI
                        target_el = next((el for el in other_els if el["name"] == target_name), None)
                        if not target_el:
                            st.error(f"❌ Target element '{target_name}' not found.")
                            st.stop()

                        # Resolve relationship type by name — exact lookup, no AI
                        all_rt = graph.get("ontology_relationships", [])
                        rt_obj = next((r for r in all_rt if r["name"] == rt_name), None)
                        if not rt_obj:
                            st.error(f"❌ Relationship type '{rt_name}' not found.")
                            st.stop()

                        # Apply direction
                        if "→" in direction:
                            from_id, to_id = sel_id, target_el["id"]
                            label = f"{element['name']} —{rt_name}→ {target_name}"
                        else:
                            from_id, to_id = target_el["id"], sel_id
                            label = f"{target_name} —{rt_name}→ {element['name']}"

                        # Direct DB write — bypasses AI entirely
                        db.create_element_relationship(
                            from_element_id=from_id,
                            to_element_id=to_id,
                            relationship_type_id=rt_obj["id"],
                            description=label,
                            instance_id=_iid,
                        )
                        load_graph.clear()
                        st.success(f"✅ {label}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ {e}")


def render_smart_registry(graph: dict):
    elements   = graph.get("elements", [])
    entity_types = graph.get("ontology_entities", [])
    entity_map = {e["id"]: e["name"] for e in entity_types}

    if not elements:
        st.info("No elements yet. Start chatting to add records to your knowledge graph.")
        return

    all_type_names = [e["name"] for e in entity_types]

    # ── Apply any staged type addition from a graph-click navigation ──────────
    # (render_inline_graph can't write reg_type_ms after the widget is up, so it
    #  stages the new type here where we're still BEFORE the widget render)
    _pending_type = st.session_state.pop("_pending_type_add", None)
    if _pending_type and _pending_type in all_type_names:
        _sticky = list(st.session_state.get("_reg_sticky", []))
        if _pending_type not in _sticky:
            _sticky.append(_pending_type)
            st.session_state["_reg_sticky"] = _sticky

    # ── Entity type multi-select with All button ──────────────────────────────
    # SHADOW-KEY PATTERN: _reg_sticky is a plain session-state key (never a widget
    # key) so Streamlit never touches it during widget-state reconciliation.
    # on_change saves the widget value into _reg_sticky each time the user edits.
    # Before every render we restore reg_type_ms from _reg_sticky (filtered to
    # types that still exist), making the selection immune to options-list changes.
    def _save_reg_sticky():
        st.session_state["_reg_sticky"] = list(st.session_state.get("reg_type_ms", []))

    _sticky_raw = st.session_state.get("_reg_sticky", [])
    _restored   = [t for t in _sticky_raw if t in all_type_names]
    st.session_state["reg_type_ms"] = _restored   # write before widget renders

    rc1, rc2 = st.columns([5, 1])
    with rc1:
        selected_types: list[str] = st.multiselect(
            "types",
            options=all_type_names,
            label_visibility="collapsed",
            placeholder="Select entity types… (use X to clear)",
            key="reg_type_ms",
            on_change=_save_reg_sticky,
        )
    with rc2:
        if st.button("All", key="reg_select_all", use_container_width=True):
            st.session_state["_reg_sticky"] = list(all_type_names)
            st.rerun()

    # ── Search bar ─────────────────────────────────────────────────────────────
    global_search = st.text_input(
        "search", placeholder="🔍 Search names, fields, values…",
        key="reg_search", label_visibility="collapsed",
    )

    # ── Guard: nothing selected → prompt ───────────────────────────────────────
    if not selected_types:
        st.markdown(
            "<div style='text-align:center;padding:48px 20px;color:#666'>"
            "<div style='font-size:2rem'>🗂</div>"
            "<div style='margin-top:8px'>Select one or more entity types above to load elements.<br>"
            "Use <b>All</b> to load everything at once.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    # ── Filtering ──────────────────────────────────────────────────────────────
    selected_et_ids = {e["id"] for e in entity_types if e["name"] in selected_types}
    filtered = [el for el in elements if el.get("entity_type_id") in selected_et_ids]

    if global_search:
        gs = global_search.lower()
        def _el_matches(el):
            if gs in el["name"].lower():
                return True
            for v in (el.get("fields") or {}).values():
                sv = str(v.get("value", v) if isinstance(v, dict) else v).lower()
                if gs in sv:
                    return True
            return False
        filtered = [el for el in filtered if _el_matches(el)]

    st.caption(f"Showing **{len(filtered)}** of **{len(elements)}** elements · types: {', '.join(selected_types)}")

    if not filtered:
        st.info("No elements match the current search/filter.")
        return

    # ── Ghost-column DataFrame ─────────────────────────────────────────────────
    df = _build_registry_df(filtered, entity_map)
    display_df = df.drop(columns=["__id"])

    # ── Row-selectable table ───────────────────────────────────────────────────
    # When nav_override is active (graph-click navigation), the table's
    # remembered row-index is stale: adding a new entity type to the filter
    # reshuffles the rows, so index-0 could now point to the wrong element.
    # Fix: use a unique key (including the destination element ID) to render a
    # fresh table with no stale selection on every programmatic navigation.
    _is_nav = st.session_state.get("nav_override", False)
    _nav_target = st.session_state.get("active_element_id") if _is_nav else None
    _table_key = f"registry_table_nav_{_nav_target}" if _is_nav else "registry_table"

    selection = st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        selection_mode="single-row",
        on_select="rerun",
        key=_table_key,
    )

    selected_rows = []
    try:
        selected_rows = selection.selection.rows
    except Exception:
        pass

    # ── Relational Sidecar ─────────────────────────────────────────────────────
    # Priority:
    #   1. nav_override (graph navigation) — use active_element_id, ignore stale table
    #   2. row selected in table
    #   3. previously active element (sticky across reruns)
    sidecar_id: int | None = None
    if _is_nav:
        sidecar_id = st.session_state.active_element_id
        st.session_state.nav_override = False          # consume the flag
    elif selected_rows:
        row_idx    = selected_rows[0]
        sidecar_id = int(df.iloc[row_idx]["__id"])
        st.session_state.active_element_id = sidecar_id
    elif st.session_state.active_element_id:
        sidecar_id = st.session_state.active_element_id

    if sidecar_id:
        # Look up in ALL elements (may be outside the current type filter)
        sel_el = next((el for el in elements if el["id"] == sidecar_id), None)
        if sel_el:
            st.markdown("---")
            render_sidecar(sel_el, graph)

    # ── Inline Graph (shares the same type filter as the registry above) ───────
    st.markdown("---")
    st.markdown("**🕸 Graph** — filtered by the types selected above")
    render_inline_graph(graph, filtered, sidecar_id)


# ══════════════════════════════════════════════════════════════════════════════
# 2a. INLINE GRAPH (embedded in Registry tab, shares the same type filter)
# ══════════════════════════════════════════════════════════════════════════════

def render_inline_graph(graph: dict, pool: list[dict], active_el_id: int | None):
    """Compact graph rendered inside the Registry tab.
    Uses streamlit-agraph for native click-to-navigate (returns clicked node ID
    directly to Python — no iframe sandbox hacks needed).
    `pool` is pre-filtered by the registry's entity-type selection for the
    'All' view; focus mode always shows all neighbors regardless of type filter.
    """
    from streamlit_agraph import agraph, Node, Edge, Config as AGraphConfig

    all_elements = graph.get("elements", [])
    el_rels      = graph.get("element_relationships", [])
    entity_map   = {e["id"]: e["name"] for e in graph.get("ontology_entities", [])}
    rel_type_map = {r["id"]: r["name"] for r in graph.get("ontology_relationships", [])}

    conn_counts: dict[int, int] = {}
    for r in el_rels:
        for eid in (r.get("from_element_id"), r.get("to_element_id")):
            if eid:
                conn_counts[eid] = conn_counts.get(eid, 0) + 1

    pool_ids = {el["id"] for el in pool}

    ig_c1, ig_c2 = st.columns([5, 1])
    with ig_c1:
        ig_search = st.text_input(
            "ig_search",
            placeholder="🔍 Search element in graph…",
            key="inline_graph_search",
            label_visibility="collapsed",
        )
    with ig_c2:
        ig_show_all = st.checkbox("All", key="inline_graph_all", value=False)

    def _expand_neighbors(center_id: int) -> set[int]:
        """Return center + all directly connected element IDs (cross-type)."""
        ids: set[int] = {center_id}
        for r in el_rels:
            fid, tid = r.get("from_element_id"), r.get("to_element_id")
            if fid == center_id and tid:
                ids.add(tid)
            elif tid == center_id and fid:
                ids.add(fid)
        return ids

    # Determine focus node set
    focus_ids: set[int] = set()
    focus_el_id: int | None = None
    focus_mode = False  # True = use all_elements for lookup (cross-type neighbors)

    if ig_show_all:
        focus_ids = set(pool_ids)
    elif ig_search:
        term = ig_search.lower()
        matches = [el for el in all_elements if term in el["name"].lower()]
        if not matches:
            st.caption("No elements match that name.")
        elif len(matches) == 1:
            focus_el_id = matches[0]["id"]
            focus_ids   = _expand_neighbors(focus_el_id)
            focus_mode  = True
        else:
            opts = {
                f"{el['name']} ({entity_map.get(el.get('entity_type_id'), '?')}) — id:{el['id']}": el["id"]
                for el in matches
            }
            chosen = st.selectbox(
                "Multiple matches — pick one:",
                options=list(opts.keys()),
                key="inline_graph_pick",
            )
            if chosen:
                focus_el_id = opts[chosen]
                focus_ids   = _expand_neighbors(focus_el_id)
                focus_mode  = True
    elif active_el_id:
        focus_el_id = active_el_id
        focus_ids   = _expand_neighbors(active_el_id)
        focus_mode  = True
    else:
        if len(pool) <= 40:
            focus_ids = set(pool_ids)
        else:
            st.markdown(
                "<div style='text-align:center;padding:32px 20px;color:#666'>"
                "<div style='font-size:2rem'>🕸</div>"
                "<div style='margin-top:8px'>Select an element in the table above, "
                "or use the search to focus the graph.</div></div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Pool: **{len(pool)}** elements · **{len(el_rels)}** relationships total")
            return

    source_pool  = all_elements if focus_mode else pool
    visible_els  = [el for el in source_pool if el["id"] in focus_ids]
    visible_ids  = {el["id"] for el in visible_els}
    visible_rels = [
        r for r in el_rels
        if r.get("from_element_id") in visible_ids and r.get("to_element_id") in visible_ids
    ]

    if not visible_els:
        st.caption("Nothing to show — adjust search or enable 'All'.")
        return

    # ── Build agraph nodes & edges ──────────────────────────────────────────
    etype_color_map: dict[str, str] = {}
    ag_nodes: list[Node] = []
    ag_edges: list[Edge] = []

    for el in visible_els:
        etype = entity_map.get(el.get("entity_type_id"), "?")
        if etype not in etype_color_map:
            etype_color_map[etype] = _GRAPH_COLORS[len(etype_color_map) % len(_GRAPH_COLORS)]

        is_hub  = el["id"] == focus_el_id
        c       = conn_counts.get(el["id"], 0)
        size    = 20 + min(c * 3, 25)
        color   = "#ffffff" if is_hub else etype_color_map[etype]
        fcolor  = "#111111"  # dark text on all nodes — readable on bright etype colors + white hub

        fields = el.get("fields") or {}
        tooltip = f"[{etype}] {el['name']} | {c} connection(s)"
        for k, v in list(fields.items())[:4]:
            val = v.get("value", v) if isinstance(v, dict) else v
            tooltip += f"\n{k}: {val}"

        ag_nodes.append(Node(
            id=str(el["id"]),
            label=el["name"],
            title=tooltip,
            size=size + (8 if is_hub else 0),
            color=color,
            font={"color": fcolor, "size": 13},
            borderWidth=4 if is_hub else 1,
            borderWidthSelected=4,
        ))

    for rel in visible_rels:
        label = rel_type_map.get(rel.get("relationship_type_id"), "")
        ag_edges.append(Edge(
            source=str(rel["from_element_id"]),
            target=str(rel["to_element_id"]),
            label=label,
            color="#888888",
            font={"size": 9, "color": "#aaaaaa"},
            arrows="to",
        ))

    ag_config = AGraphConfig(
        height=460,
        width="100%",
        directed=True,
        physics=True,
        hierarchical=False,
        nodeHighlightBehavior=True,
        highlightColor="#f0f0f0",
        collapsible=False,
        node={"labelProperty": "label", "renderLabel": True},
        link={"labelProperty": "label", "renderLabel": True},
    )

    clicked_node = agraph(nodes=ag_nodes, edges=ag_edges, config=ag_config)

    # ── Handle node click → navigate ────────────────────────────────────────
    if clicked_node:
        try:
            clicked_id = int(clicked_node)
        except (ValueError, TypeError):
            clicked_id = None

        if clicked_id and clicked_id != active_el_id:
            clicked_el = next((el for el in all_elements if el["id"] == clicked_id), None)
            if clicked_el:
                et_name = entity_map.get(clicked_el.get("entity_type_id"))
                if et_name:
                    # Can't write reg_type_ms here — the widget with that key is
                    # already rendered. Stage the type addition for the next run.
                    st.session_state["_pending_type_add"] = et_name
            st.session_state.active_element_id = clicked_id
            st.session_state.nav_override = True
            st.rerun()

    # ── Legend & caption ────────────────────────────────────────────────────
    if etype_color_map:
        legend = " &nbsp;&nbsp; ".join(
            f"<span style='color:{c};font-weight:bold'>■</span> {t}"
            for t, c in etype_color_map.items()
        )
        st.markdown(f"**Legend:** {legend}", unsafe_allow_html=True)

    st.caption(
        f"**{len(visible_els)}** node(s) · **{len(visible_rels)}** edge(s) "
        "· Click any node to navigate to it · 'All' shows the full filtered set"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 2b. FOCUS MODE NAVIGATOR (standalone Graph tab — full exploration)
# ══════════════════════════════════════════════════════════════════════════════

def render_focus_graph(graph: dict):
    elements    = graph.get("elements", [])
    el_rels     = graph.get("element_relationships", [])
    entity_map  = {e["id"]: e["name"] for e in graph.get("ontology_entities", [])}
    rel_type_map = {r["id"]: r["name"] for r in graph.get("ontology_relationships", [])}

    # Connection counts for node sizing
    conn_counts: dict[int, int] = {}
    for r in el_rels:
        for eid in (r.get("from_element_id"), r.get("to_element_id")):
            if eid:
                conn_counts[eid] = conn_counts.get(eid, 0) + 1

    all_type_names_g = [e["name"] for e in graph.get("ontology_entities", [])]

    # ── Row 1: Entity type filter + Full graph checkbox ────────────────────────
    gf_col1, gf_col2 = st.columns([5, 1])
    with gf_col1:
        _prior_g = [t for t in st.session_state.get("graph_et_filter", []) if t in all_type_names_g]
        graph_et_filter: list[str] = st.multiselect(
            "Filter by type",
            options=all_type_names_g,
            default=_prior_g,
            label_visibility="collapsed",
            placeholder="Filter by entity type (leave empty = all)…",
            key=None,
        )
        st.session_state["graph_et_filter"] = graph_et_filter
    with gf_col2:
        show_all = st.checkbox("Full graph", key="focus_all", value=False)

    # ── Row 2: Search box ──────────────────────────────────────────────────────
    focus_search = st.text_input(
        "focus", placeholder="🔍 Search element name…",
        key="focus_search", label_visibility="collapsed",
    )

    # Apply entity type pre-filter
    if graph_et_filter:
        et_id_filter = {e["id"] for e in graph.get("ontology_entities", []) if e["name"] in graph_et_filter}
        pool = [el for el in elements if el.get("entity_type_id") in et_id_filter]
    else:
        pool = elements

    # ── Determine visible nodes ────────────────────────────────────────────────
    focus_ids: set[int] = set()
    focus_el_id: int | None = None

    if show_all:
        focus_ids = {el["id"] for el in pool}
    elif focus_search:
        term = focus_search.lower()
        matches = [el for el in pool if term in el["name"].lower()]
        if not matches:
            st.caption("No elements match — try a different name.")
        elif len(matches) == 1:
            focus_el_id = matches[0]["id"]
            focus_ids.add(focus_el_id)
            for r in el_rels:
                if r.get("from_element_id") == focus_el_id:
                    focus_ids.add(r["to_element_id"])
                elif r.get("to_element_id") == focus_el_id:
                    focus_ids.add(r["from_element_id"])
        else:
            # Multiple matches — let the user choose
            options_map = {
                f"{el['name']} ({entity_map.get(el.get('entity_type_id'), '?')}) — id:{el['id']}": el["id"]
                for el in matches
            }
            chosen_label = st.selectbox(
                "Multiple matches — pick one:",
                options=list(options_map.keys()),
                key="graph_focus_pick",
            )
            if chosen_label:
                focus_el_id = options_map[chosen_label]
                focus_ids.add(focus_el_id)
                for r in el_rels:
                    if r.get("from_element_id") == focus_el_id:
                        focus_ids.add(r["to_element_id"])
                    elif r.get("to_element_id") == focus_el_id:
                        focus_ids.add(r["from_element_id"])
    elif st.session_state.active_element_id:
        aid = st.session_state.active_element_id
        focus_ids.add(aid)
        focus_el_id = aid
        for r in el_rels:
            if r.get("from_element_id") == aid:
                focus_ids.add(r["to_element_id"])
            elif r.get("to_element_id") == aid:
                focus_ids.add(r["from_element_id"])

    if not focus_ids:
        st.markdown(
            "<div style='text-align:center;padding:60px 20px;color:#666'>"
            "<div style='font-size:3rem'>🕸</div>"
            "<div style='font-size:1.1rem;margin-top:12px'><b>Focus Mode</b></div>"
            "<div style='margin-top:8px'>Search for an element above, or select one from the Registry tab.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        if elements:
            st.caption(f"Graph has **{len(elements)}** elements · **{len(el_rels)}** relationships · Use 'Full graph' to see all.")
        return

    visible_els  = [el for el in elements if el["id"] in focus_ids]
    visible_ids  = {el["id"] for el in visible_els}
    visible_rels = [r for r in el_rels
                    if r.get("from_element_id") in visible_ids and r.get("to_element_id") in visible_ids]

    try:
        from pyvis.network import Network
        import tempfile

        net = Network(height="460px", width="100%", directed=True,
                      bgcolor="#0e1117", font_color="white")
        net.barnes_hut()

        etype_colors: dict[str, str] = {}

        for el in visible_els:
            etype = entity_map.get(el.get("entity_type_id"), "?")
            if etype not in etype_colors:
                etype_colors[etype] = _GRAPH_COLORS[len(etype_colors) % len(_GRAPH_COLORS)]

            c      = conn_counts.get(el["id"], 0)
            size   = 18 + min(c * 4, 32)
            is_hub = el["id"] == focus_el_id or el["id"] == st.session_state.active_element_id

            fields      = el.get("fields") or {}
            field_lines = "\n".join(
                f"{k}: {v.get('value', v) if isinstance(v, dict) else v}"
                for k, v in list(fields.items())[:5]
            )
            title = f"[{etype}] {el['name']}\n{c} connection(s)\n{field_lines}"

            net.add_node(
                el["id"],
                label=el["name"],
                title=title,
                color="#ffffff" if is_hub else etype_colors[etype],
                size=size + (12 if is_hub else 0),
                borderWidth=4 if is_hub else 1,
                font={"color": "#111" if is_hub else "white", "size": 13 if is_hub else 11},
            )

        for rel in visible_rels:
            label = rel_type_map.get(rel.get("relationship_type_id"), "")
            src_c = conn_counts.get(rel.get("from_element_id"), 1)
            tgt_c = conn_counts.get(rel.get("to_element_id"), 1)
            width = max(1, min(int((src_c + tgt_c) / 5), 5))
            net.add_edge(rel["from_element_id"], rel["to_element_id"],
                         label=label, width=width)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w") as f:
            net.save_graph(f.name)
            html = open(f.name).read()
            _os.unlink(f.name)

        fp = ",".join(str(i) for i in sorted(focus_ids))
        html = html.replace("</body>", f"<!-- ramen-focus:{fp} --></body>")
        st.components.v1.html(html, height=480, scrolling=False)

        if etype_colors:
            legend = " &nbsp;&nbsp; ".join(
                f"<span style='color:{c};font-weight:bold'>■</span> {t}"
                for t, c in etype_colors.items()
            )
            st.markdown(f"**Legend:** {legend}", unsafe_allow_html=True)

        st.caption(
            f"Showing **{len(visible_els)}** node(s) · **{len(visible_rels)}** edge(s) · "
            f"Node size = connection count · White node = focus"
        )

    except ImportError:
        st.json({"visible": [el["name"] for el in visible_els]})


# ══════════════════════════════════════════════════════════════════════════════
# 3. BUSINESS HEALTH DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

def render_health_dashboard(graph: dict):
    entities  = graph.get("ontology_entities", [])
    elements  = graph.get("elements", [])
    rel_types = graph.get("ontology_relationships", [])
    el_rels   = graph.get("element_relationships", [])

    if not entities:
        st.info("No entity types yet. Start chatting to build your ontology.")
        return

    st.subheader("📊 Data Completeness")

    # ── Entity type filter ─────────────────────────────────────────────────────
    all_et_names = [e["name"] for e in entities]
    _ont_prior = [t for t in st.session_state.get("ont_type_ms", all_et_names) if t in all_et_names]
    st.session_state["ont_type_ms"] = _ont_prior   # pre-set before widget renders (no default= quirk)
    oc1, oc2 = st.columns([5, 1])
    with oc1:
        ont_selected = st.multiselect(
            "ont_filter",
            options=all_et_names,
            placeholder="Filter entity types… (use X to clear)",
            label_visibility="collapsed",
            key="ont_type_ms",
        )
    with oc2:
        if st.button("All", key="ont_all", use_container_width=True):
            st.session_state["ont_type_ms"] = list(all_et_names)
            st.rerun()

    ont_selected_set = set(ont_selected) if ont_selected else set(all_et_names)
    entities_shown = [e for e in entities if e["name"] in ont_selected_set]

    for et in entities_shown:
        et_els = [el for el in elements if el.get("entity_type_id") == et["id"]]
        count  = len(et_els)

        # Connection count for this entity type's elements
        et_ids = {el["id"] for el in et_els}
        et_conn = sum(
            1 for r in el_rels
            if r.get("from_element_id") in et_ids or r.get("to_element_id") in et_ids
        )

        header = f"**{et['name']}** — {count} element(s) · {et_conn} relationship(s)"
        with st.expander(header, expanded=(count > 0)):
            desc = et.get("description", "")
            if desc:
                st.markdown(f"> {desc}")
            else:
                st.markdown(
                    "_No semantic description yet. Ask RAMEN: "
                    f"\"update the {et['name']} entity description based on what you know\"_",
                    unsafe_allow_html=False,
                )

            if count == 0:
                st.info("No elements in this type yet.")
                continue

            # Field presence scores
            field_counts: dict[str, int] = {}
            for el in et_els:
                for k, v in (el.get("fields") or {}).items():
                    val = v.get("value", v) if isinstance(v, dict) else v
                    if val not in (None, "", "null"):
                        field_counts[k] = field_counts.get(k, 0) + 1

            if field_counts:
                st.markdown("**Field Density (ghost-column coverage):**")
                sorted_fields = sorted(field_counts.items(), key=lambda x: -x[1])
                for fname, present in sorted_fields:
                    pct = present / count
                    bar_label = f"`{fname}` — {present}/{count} ({int(pct * 100)}%)"
                    st.progress(pct, text=bar_label)

                debt = [f"`{k}`" for k, v in sorted_fields if v < count * 0.7]
                if debt:
                    st.warning(
                        f"⚠️ **Data Debt:** {', '.join(debt)} are sparsely populated. "
                        f"Ask RAMEN to fill missing values."
                    )
            else:
                st.info("Elements exist but no fields have been recorded yet.")

    # ── Relationship type overview ─────────────────────────────────────────────
    if rel_types:
        st.markdown("---")
        st.subheader("🔗 Relationship Types")
        et_id_map = {e["id"]: e["name"] for e in entities}
        rows = [
            {
                "Relationship": r["name"],
                "From": et_id_map.get(r.get("from_entity_type_id"), "?"),
                "To": et_id_map.get(r.get("to_entity_type_id"), "?"),
                "Description": r.get("description", ""),
            }
            for r in rel_types
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ── Danger Zone ────────────────────────────────────────────────────────────
    st.markdown("---")
    with st.expander("⚠️ Danger Zone", expanded=False):
        inst_name = st.session_state.get("active_instance_name", "this KB")
        st.warning(
            f"**Wipe \"{inst_name}\"** — permanently deletes all elements, "
            "entity types, and relationship types. The knowledge base itself "
            "is kept so you can start fresh."
        )
        _confirmed = st.checkbox(
            "I understand this cannot be undone",
            key="wipe_kb_confirm",
        )
        if st.button(
            "🗑️ Wipe all content",
            key="wipe_kb_btn",
            disabled=not _confirmed,
            type="primary",
        ):
            _iid = st.session_state.active_instance_id
            counts = db.wipe_instance_data(_iid)
            load_graph.clear()
            # Clear filter state so the now-empty KB renders cleanly
            for _fkey in ("reg_type_ms", "_reg_sticky", "graph_et_filter", "ont_type_ms",
                          "reg_search", "inline_graph_search", "focus_search",
                          "graph_focus_pick", "wipe_kb_confirm"):
                st.session_state.pop(_fkey, None)
            st.session_state["_last_seen_iid"] = None  # force filter reset on rerun
            els     = counts.get("elements", 0)
            rels    = counts.get("element_relationships", 0)
            ent_tys = counts.get("ontology_entities", 0)
            rel_tys = counts.get("ontology_relationships", 0)
            st.success(
                f"Wiped: {els} element(s), {rels} relationship(s), "
                f"{ent_tys} entity type(s), {rel_tys} relationship type(s)."
            )
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# 4. REASONING LEDGER
# ══════════════════════════════════════════════════════════════════════════════

def render_ledger():
    st.subheader("📋 Reasoning Ledger")
    st.caption("Plain-English log of every action the agent has taken this session.")

    if not st.session_state.audit_log:
        st.info("No actions yet. Start chatting to build the ledger.")
        return

    if st.button("🗑 Clear ledger", key="clear_ledger"):
        st.session_state.audit_log = []
        st.rerun()

    for i, entry in enumerate(st.session_state.audit_log):
        ic_col, ts_col, body_col = st.columns([0.06, 0.1, 0.84])
        with ic_col:
            st.markdown(f"<div style='font-size:1.4rem;text-align:center'>{entry['icon']}</div>",
                        unsafe_allow_html=True)
        with ts_col:
            st.markdown(
                f"<div style='color:#888;font-size:0.78rem;padding-top:6px'>{entry['ts']}</div>",
                unsafe_allow_html=True,
            )
        with body_col:
            st.markdown(
                f"**{entry['label']}** &nbsp;<span style='color:#888;font-size:0.85rem'>_{entry['user'][:70]}_</span>",
                unsafe_allow_html=True,
            )
            st.markdown(entry["summary"])

        if i < len(st.session_state.audit_log) - 1:
            st.divider()


# ══════════════════════════════════════════════════════════════════════════════
# MODE BADGE
# ══════════════════════════════════════════════════════════════════════════════

def _mode_badge(mode: str) -> str:
    return {
        "create":  "⚡ INSERT",
        "update":  "⚡ UPDATE",
        "set":     "⚡ BULK UPDATE",
        "merge":   "🤝 MERGE",
        "same_as": "🔗 SAME_AS",
        "delete":  "🗑 DELETE",
        "invert":  "🔀 INVERT",
        "query":   "🔍 QUERY",
        "confirm": "🟠 CONFIRM",
        "ontology": "🧠 ONTOLOGY",
    }.get(mode, "")


# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

logo_col, title_col = st.columns([0.2, 1], vertical_alignment="center")
with logo_col:
    _logo_path = _os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)),
        "artifacts", "ramen-app", "public", "ramen_logo.png",
    )
    if _os.path.exists(_logo_path):
        with open(_logo_path, "rb") as _f:
            st.image(_f.read(), width=100)
    else:
        st.markdown("🍜")
with title_col:
    st.title("RAMEN: Relational Agentic Memory & Emergent Network")
    st.caption("Your living, agent-managed knowledge graph. Replace loose spreadsheets for good.")

# ── Instance Selector ─────────────────────────────────────────────────────────
try:
    _all_instances = db.list_instances()
except Exception:
    _all_instances = []

_inst_col1, _inst_col2, _inst_col3 = st.columns([2, 1, 1], gap="small")
with _inst_col1:
    _inst_options = {i["name"]: i["id"] for i in _all_instances} if _all_instances else {_DEFAULT_INSTANCE_NAME: _DEFAULT_INSTANCE_ID}
    _inst_names = list(_inst_options.keys())
    _cur_name = st.session_state.active_instance_name
    _cur_idx = _inst_names.index(_cur_name) if _cur_name in _inst_names else 0
    _sel_name = st.selectbox(
        "🗂 Active Knowledge Base",
        _inst_names,
        index=_cur_idx,
        label_visibility="collapsed",
        key="inst_selector",
    )
    if _sel_name != st.session_state.active_instance_name:
        _new_iid = _inst_options[_sel_name]
        st.session_state.active_instance_name = _sel_name
        st.session_state.active_instance_id   = _new_iid
        st.session_state.active_element_id    = None
        st.session_state.pending_request      = None
        st.session_state.pending_actions      = None
        st.query_params["kb"] = _new_iid      # persist in URL so reload lands here
        load_graph.clear()
        st.rerun()

with _inst_col2:
    _new_inst_name = st.text_input(
        "New KB name", placeholder="New knowledge base…",
        label_visibility="collapsed", key="new_inst_name"
    )
with _inst_col3:
    if st.button("＋ Create KB", use_container_width=True):
        _ni = _new_inst_name.strip()
        if _ni:
            try:
                _created = db.create_instance(_ni)
                if _created:
                    st.session_state.active_instance_id   = _created["id"]
                    st.session_state.active_instance_name = _created["name"]
                    st.session_state.active_element_id    = None
                    st.session_state.pending_request      = None
                    st.session_state.pending_actions      = None
                    st.query_params["kb"] = _created["id"]  # persist in URL
                    load_graph.clear()
                    st.success(f"Created **\"{_ni}\"** (code: {_created.get('code', '?')})")
                    st.rerun()
                else:
                    st.error("Failed to create knowledge base.")
            except Exception as _e:
                st.error(f"Error: {_e}")
        else:
            st.warning("Enter a name for the new knowledge base.")

st.markdown(
    f"<div style='color:#666;font-size:0.8rem;margin-bottom:4px'>"
    f"Knowledge base: <b>{st.session_state.active_instance_name}</b> "
    f"· code: <code>{st.session_state.active_instance_id[:8]}</code>"
    f"</div>",
    unsafe_allow_html=True,
)
st.divider()

chat_col, main_col = st.columns([1, 2], gap="large")

# ── Chat ────────────────────────────────────────────────────────────────────────
with chat_col:
    st.header("💬 Chat")

    if st.session_state.last_result:
        badge = _mode_badge(st.session_state.last_result.get("mode", ""))
        if badge:
            st.caption(f"Last operation: {badge}")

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

    user_input = st.chat_input("Describe an entity, record, relationship, or ask a question…")

    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("Ramen is thinking…"):
            try:
                history = st.session_state.messages[:-1]

                _focused_id = st.session_state.get("active_element_id")
                _iid = st.session_state.active_instance_id
                if st.session_state.pending_request and st.session_state.pending_actions:
                    if _is_confirmation(user_input):
                        result = brain.process_input(
                            st.session_state.pending_request,
                            _iid,
                            chat_history=history,
                            confirmed=True,
                            pending_actions=st.session_state.pending_actions,
                            focused_element_id=_focused_id,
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
                        st.session_state.pending_request = None
                        st.session_state.pending_actions = None
                        result = brain.process_input(
                            user_input, _iid, chat_history=history, focused_element_id=_focused_id
                        )
                else:
                    result = brain.process_input(
                        user_input, _iid, chat_history=history, focused_element_id=_focused_id
                    )

                if result.get("pending_confirmation"):
                    st.session_state.pending_request = user_input
                    st.session_state.pending_actions = result.get("planned_actions")

                st.session_state.last_result = result
                _append_audit(user_input, result)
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


# ── Main panel ──────────────────────────────────────────────────────────────────
with main_col:
    graph = load_graph(st.session_state.active_instance_id)

    # If we just navigated via a graph-node click, ensure the element's entity
    # type is present in the registry filter so it becomes visible.
    _pending_nav = st.session_state.get("_pending_nav_id")
    if "_pending_nav_id" in st.session_state:
        del st.session_state["_pending_nav_id"]
    if _pending_nav:
        _nav_el = next((el for el in graph.get("elements", []) if el["id"] == _pending_nav), None)
        if _nav_el:
            _nav_et = next(
                (e["name"] for e in graph.get("ontology_entities", [])
                 if e["id"] == _nav_el.get("entity_type_id")),
                None,
            )
            if _nav_et:
                _cur_ms = list(st.session_state.get("reg_type_ms", []))
                if _nav_et not in _cur_ms:
                    _cur_ms.append(_nav_et)
                    st.session_state["reg_type_ms"] = _cur_ms

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Entity Types", len(graph.get("ontology_entities", [])))
    m2.metric("Rel Types",    len(graph.get("ontology_relationships", [])))
    m3.metric("Elements",     len(graph.get("elements", [])))
    m4.metric("Relationships",len(graph.get("element_relationships", [])))

    tab_registry, tab_ontology, tab_ledger = st.tabs(
        ["🗂 Registry & Graph", "🏗 Ontology", "📋 Ledger"]
    )

    with tab_registry:
        render_smart_registry(graph)

    with tab_ontology:
        render_health_dashboard(graph)

    with tab_ledger:
        render_ledger()
