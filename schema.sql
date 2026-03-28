-- ═══════════════════════════════════════════════════════════════════════════
-- RAMEN Knowledge Graph — Complete Supabase Schema
-- Fresh install: run this file ONCE in Supabase Dashboard → SQL Editor
--
-- Includes: pgvector, 5 tables (instances + 4 core), indexes, constraints,
--           and 3 instance-scoped RPC functions for semantic search.
--
-- EXISTING USERS upgrading from V1 (no instances):
--   Run schema_migration_v1_to_v2.sql instead of this file.
-- ═══════════════════════════════════════════════════════════════════════════

-- 0. Required extension
CREATE EXTENSION IF NOT EXISTS vector;

-- ─────────────────────────────────────────────────────────────────────────────
-- 1. INSTANCES  (knowledge base registry — multi-tenancy)
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS instances (
    id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    name       TEXT        NOT NULL,
    code       TEXT        NOT NULL UNIQUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Seed the default knowledge base
INSERT INTO instances (id, name, code)
VALUES ('00000000-0000-0000-0000-000000000001', 'Default', 'default')
ON CONFLICT (id) DO NOTHING;

-- ─────────────────────────────────────────────────────────────────────────────
-- 2. ONTOLOGY ENTITY TYPES
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ontology_entities (
    id          BIGSERIAL   PRIMARY KEY,
    instance_id UUID        NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    name        TEXT        NOT NULL,
    description TEXT        NOT NULL,
    embedding   vector(1536),
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT ontology_entities_instance_name_key UNIQUE (instance_id, name)
);

-- ─────────────────────────────────────────────────────────────────────────────
-- 3. ONTOLOGY RELATIONSHIP TYPES
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ontology_relationships (
    id                   BIGSERIAL   PRIMARY KEY,
    instance_id          UUID        NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    name                 TEXT        NOT NULL,
    description          TEXT        NOT NULL,
    from_entity_type_id  BIGINT      NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    to_entity_type_id    BIGINT      NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    created_at           TIMESTAMPTZ DEFAULT NOW(),
    CONSTRAINT ontology_relationships_instance_name_key UNIQUE (instance_id, name)
);

-- ─────────────────────────────────────────────────────────────────────────────
-- 4. ELEMENTS  (specific records)
-- ─────────────────────────────────────────────────────────────────────────────
-- fields JSONB structure:
--   {
--     "<field_name>": {
--       "value":       <any>,
--       "type":        "text" | "number" | "date" | "boolean",
--       "description": "<AI-generated business description>"
--     }
--   }
CREATE TABLE IF NOT EXISTS elements (
    id             BIGSERIAL   PRIMARY KEY,
    instance_id    UUID        NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    name           TEXT        NOT NULL,
    entity_type_id BIGINT      NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    fields         JSONB       NOT NULL DEFAULT '{}',
    embedding      vector(1536),
    created_at     TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────────────────────
-- 5. ELEMENT RELATIONSHIPS  (edges between records)
-- ─────────────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS element_relationships (
    id                   BIGSERIAL   PRIMARY KEY,
    instance_id          UUID        NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    from_element_id      BIGINT      NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    to_element_id        BIGINT      NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    relationship_type_id BIGINT      NOT NULL REFERENCES ontology_relationships(id) ON DELETE CASCADE,
    description          TEXT        NOT NULL,
    created_at           TIMESTAMPTZ DEFAULT NOW()
);

-- ─────────────────────────────────────────────────────────────────────────────
-- 6. INDEXES
-- ─────────────────────────────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_ont_entities_instance  ON ontology_entities(instance_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_instance      ON ontology_relationships(instance_id);
CREATE INDEX IF NOT EXISTS idx_elements_instance      ON elements(instance_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_instance       ON element_relationships(instance_id);

CREATE INDEX IF NOT EXISTS idx_elements_entity_type   ON elements(entity_type_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_from           ON element_relationships(from_element_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_to             ON element_relationships(to_element_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_from          ON ontology_relationships(from_entity_type_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_to            ON ontology_relationships(to_entity_type_id);

-- Vector indexes (IVFFlat — uncomment once you have ≥100 rows per table):
-- CREATE INDEX IF NOT EXISTS idx_entity_embeddings  ON ontology_entities USING ivfflat (embedding vector_cosine_ops) WITH (lists = 10);
-- CREATE INDEX IF NOT EXISTS idx_element_embeddings ON elements           USING ivfflat (embedding vector_cosine_ops) WITH (lists = 50);

-- ─────────────────────────────────────────────────────────────────────────────
-- 7. RPC FUNCTIONS — Instance-scoped semantic search
-- ─────────────────────────────────────────────────────────────────────────────

-- 7a. match_entity_types
--     Cosine similarity search across entity types within an instance.
CREATE OR REPLACE FUNCTION match_entity_types(
    query_embedding  vector(1536),
    match_threshold  float,
    match_count      int,
    p_instance_id    uuid DEFAULT NULL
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
      AND (p_instance_id IS NULL OR oe.instance_id = p_instance_id)
    ORDER BY oe.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;


-- 7b. match_elements_global
--     Cosine similarity search across ALL elements within an instance.
--     Used as fallback when ILIKE finds no name matches (e.g. fuzzy merge).
CREATE OR REPLACE FUNCTION match_elements_global(
    query_embedding vector(1536),
    match_threshold float,
    match_count     int,
    p_instance_id   uuid DEFAULT NULL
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
      AND (p_instance_id IS NULL OR e.instance_id = p_instance_id)
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;


-- 7c. match_elements_within_entity
--     Scoped cosine similarity search within a specific entity type.
--     Core function for the Two-Step Reconciliation Funnel.
CREATE OR REPLACE FUNCTION match_elements_within_entity(
    query_embedding    vector(1536),
    target_ontology_id bigint,
    match_threshold    float,
    match_count        int,
    p_instance_id      uuid DEFAULT NULL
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
      AND (p_instance_id IS NULL OR e.instance_id = p_instance_id)
    ORDER BY e.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
