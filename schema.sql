-- ═══════════════════════════════════════════════════════════════════════════
-- Ramen Knowledge Graph — Complete Supabase Schema (Phase 2)
-- Run in: Supabase Dashboard → SQL Editor → New Query
-- ═══════════════════════════════════════════════════════════════════════════

-- 0. Enable pgvector (required for embedding columns and similarity search)
CREATE EXTENSION IF NOT EXISTS vector;

-- ─────────────────────────────────────────────────────────────────────────────
-- 1. ONTOLOGY ENTITY TYPES
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ontology_entities (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT        NOT NULL UNIQUE,
    description TEXT        NOT NULL,
    embedding   vector(1536),                    -- text-embedding-3-small
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

-- Add embedding column if upgrading from Phase 1
ALTER TABLE ontology_entities ADD COLUMN IF NOT EXISTS embedding vector(1536);

-- ─────────────────────────────────────────────────────────────────────────────
-- 2. ONTOLOGY RELATIONSHIP TYPES
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ontology_relationships (
    id                   BIGSERIAL PRIMARY KEY,
    name                 TEXT    NOT NULL UNIQUE,
    description          TEXT    NOT NULL,
    from_entity_type_id  BIGINT  NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    to_entity_type_id    BIGINT  NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    created_at           TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────────────────────
-- 3. ELEMENTS  (specific records)
-- ─────────────────────────────────────────────────────────────────────────────
-- fields JSONB structure:
--   {
--     "<field_name>": {
--       "value":       <any>,
--       "description": "<mandatory business description>"
--     },
--     ...
--   }
CREATE TABLE IF NOT EXISTS elements (
    id             BIGSERIAL PRIMARY KEY,
    name           TEXT    NOT NULL,
    entity_type_id BIGINT  NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    fields         JSONB   NOT NULL DEFAULT '{}',
    embedding      vector(1536),                 -- text-embedding-3-small
    created_at     TIMESTAMPTZ DEFAULT NOW()
);

-- Add embedding column if upgrading from Phase 1
ALTER TABLE elements ADD COLUMN IF NOT EXISTS embedding vector(1536);

-- ─────────────────────────────────────────────────────────────────────────────
-- 4. ELEMENT RELATIONSHIPS  (links between specific records)
-- ─────────────────────────────────────────────────────────────────────────────
-- description: mandatory business narrative for this specific relationship instance
CREATE TABLE IF NOT EXISTS element_relationships (
    id                   BIGSERIAL PRIMARY KEY,
    from_element_id      BIGINT NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    to_element_id        BIGINT NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    relationship_type_id BIGINT NOT NULL REFERENCES ontology_relationships(id) ON DELETE CASCADE,
    description          TEXT   NOT NULL,
    created_at           TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────────────────────
-- 5. INDEXES
-- ─────────────────────────────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_elements_entity_type  ON elements(entity_type_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_from          ON element_relationships(from_element_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_to            ON element_relationships(to_element_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_from         ON ontology_relationships(from_entity_type_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_to           ON ontology_relationships(to_entity_type_id);

-- Vector indexes (IVFFlat for cosine similarity — add AFTER you have data)
-- Uncomment once you have at least ~100 rows in each table:
-- CREATE INDEX IF NOT EXISTS idx_entity_embeddings  ON ontology_entities USING ivfflat (embedding vector_cosine_ops) WITH (lists = 10);
-- CREATE INDEX IF NOT EXISTS idx_element_embeddings ON elements           USING ivfflat (embedding vector_cosine_ops) WITH (lists = 50);

-- ─────────────────────────────────────────────────────────────────────────────
-- 6. RPC FUNCTIONS — Scoped Semantic Search
-- ─────────────────────────────────────────────────────────────────────────────

-- 6a. match_entity_types
--     Cosine similarity search across ALL entity types.
--     Returns rows sorted by similarity DESC.
CREATE OR REPLACE FUNCTION match_entity_types(
    query_embedding  vector(1536),
    match_threshold  float,
    match_count      int
)
RETURNS TABLE (
    id          bigint,
    name        text,
    description text,
    similarity  float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        oe.id,
        oe.name,
        oe.description,
        1 - (oe.embedding <=> query_embedding) AS similarity
    FROM ontology_entities oe
    WHERE oe.embedding IS NOT NULL
      AND 1 - (oe.embedding <=> query_embedding) > match_threshold
    ORDER BY oe.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;


-- 6b. match_elements_global
--     Un-scoped cosine similarity search across ALL elements.
--     Used as fallback when ILIKE finds no name matches (e.g. fuzzy merge).
CREATE OR REPLACE FUNCTION match_elements_global(
    query_embedding vector(1536),
    match_threshold float,
    match_count     int
)
RETURNS TABLE (
    id             bigint,
    name           text,
    entity_type_id bigint,
    fields         jsonb,
    similarity     float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        e.id,
        e.name,
        e.entity_type_id,
        e.fields,
        1 - (e.embedding <=> query_embedding) AS similarity
    FROM elements e
    WHERE e.embedding IS NOT NULL
      AND 1 - (e.embedding <=> query_embedding) > match_threshold
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;


-- 6c. match_elements_within_entity
--     Scoped cosine similarity search — ONLY within a specific entity type.
--     This is the key function for the Two-Step Reconciliation Funnel.
CREATE OR REPLACE FUNCTION match_elements_within_entity(
    query_embedding    vector(1536),
    target_ontology_id bigint,
    match_threshold    float,
    match_count        int
)
RETURNS TABLE (
    id             bigint,
    name           text,
    entity_type_id bigint,
    fields         jsonb,
    similarity     float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        e.id,
        e.name,
        e.entity_type_id,
        e.fields,
        1 - (e.embedding <=> query_embedding) AS similarity
    FROM elements e
    WHERE e.entity_type_id = target_ontology_id
      AND e.embedding IS NOT NULL
      AND 1 - (e.embedding <=> query_embedding) > match_threshold
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
