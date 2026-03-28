-- ═══════════════════════════════════════════════════════════════════════════
-- RAMEN Knowledge Graph — V1 → V2 Migration (Multi-instance upgrade)
--
-- FOR EXISTING USERS ONLY — if you already have data in a V1 schema
-- (tables without instance_id columns).
--
-- NEW INSTALLS: run schema.sql instead — it includes everything from scratch.
--
-- What this does:
--   • Creates the 'instances' table and seeds the Default knowledge base
--   • Adds instance_id FK to all 4 core tables
--   • Migrates existing rows to the Default instance
--   • Drops old global UNIQUE constraints, adds per-instance ones
--   • Replaces the 3 RPC functions with instance-scoped versions
--
-- Run ONCE in: Supabase Dashboard → SQL Editor → New Query
-- ═══════════════════════════════════════════════════════════════════════════

-- 1. Create instances table
CREATE TABLE IF NOT EXISTS instances (
    id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    name       TEXT        NOT NULL,
    code       TEXT        NOT NULL UNIQUE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 2. Insert a hard-coded Default instance for existing data
INSERT INTO instances (id, name, code)
VALUES ('00000000-0000-0000-0000-000000000001', 'Default', 'default')
ON CONFLICT (id) DO NOTHING;

-- 3. Add instance_id columns (nullable first so existing rows can be migrated)
ALTER TABLE ontology_entities      ADD COLUMN IF NOT EXISTS instance_id UUID REFERENCES instances(id) ON DELETE CASCADE;
ALTER TABLE ontology_relationships ADD COLUMN IF NOT EXISTS instance_id UUID REFERENCES instances(id) ON DELETE CASCADE;
ALTER TABLE elements               ADD COLUMN IF NOT EXISTS instance_id UUID REFERENCES instances(id) ON DELETE CASCADE;
ALTER TABLE element_relationships  ADD COLUMN IF NOT EXISTS instance_id UUID REFERENCES instances(id) ON DELETE CASCADE;

-- 4. Migrate ALL existing rows to the Default instance
UPDATE ontology_entities     SET instance_id = '00000000-0000-0000-0000-000000000001' WHERE instance_id IS NULL;
UPDATE ontology_relationships SET instance_id = '00000000-0000-0000-0000-000000000001' WHERE instance_id IS NULL;
UPDATE elements               SET instance_id = '00000000-0000-0000-0000-000000000001' WHERE instance_id IS NULL;
UPDATE element_relationships  SET instance_id = '00000000-0000-0000-0000-000000000001' WHERE instance_id IS NULL;

-- 5. Enforce NOT NULL
ALTER TABLE ontology_entities      ALTER COLUMN instance_id SET NOT NULL;
ALTER TABLE ontology_relationships ALTER COLUMN instance_id SET NOT NULL;
ALTER TABLE elements               ALTER COLUMN instance_id SET NOT NULL;
ALTER TABLE element_relationships  ALTER COLUMN instance_id SET NOT NULL;

-- 6. Drop old global UNIQUE constraints (name must only be unique per-instance now)
ALTER TABLE ontology_entities      DROP CONSTRAINT IF EXISTS ontology_entities_name_key;
ALTER TABLE ontology_relationships DROP CONSTRAINT IF EXISTS ontology_relationships_name_key;

-- 7. Add per-instance unique constraints (guarded — safe to run more than once)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'ontology_entities_instance_name_key'
    ) THEN
        ALTER TABLE ontology_entities ADD CONSTRAINT ontology_entities_instance_name_key UNIQUE (instance_id, name);
    END IF;

    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'ontology_relationships_instance_name_key'
    ) THEN
        ALTER TABLE ontology_relationships ADD CONSTRAINT ontology_relationships_instance_name_key UNIQUE (instance_id, name);
    END IF;
END;
$$;

-- 8. Indexes for instance_id filtering
CREATE INDEX IF NOT EXISTS idx_ont_entities_instance ON ontology_entities(instance_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_instance     ON ontology_relationships(instance_id);
CREATE INDEX IF NOT EXISTS idx_elements_instance     ON elements(instance_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_instance      ON element_relationships(instance_id);

-- ─────────────────────────────────────────────────────────────────────────────
-- 9. Update RPC functions — all accept an optional p_instance_id parameter
-- ─────────────────────────────────────────────────────────────────────────────

-- 9a. match_entity_types — now instance-scoped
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


-- 9b. match_elements_global — now instance-scoped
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


-- 9c. match_elements_within_entity — now instance-scoped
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
