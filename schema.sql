-- Ramen Knowledge Graph — Supabase Schema
-- Run this in your Supabase SQL editor (Dashboard → SQL Editor → New Query)

-- 1. Ontology Entity Types
CREATE TABLE IF NOT EXISTS ontology_entities (
    id          BIGSERIAL PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

-- 2. Ontology Relationship Types
CREATE TABLE IF NOT EXISTS ontology_relationships (
    id                   BIGSERIAL PRIMARY KEY,
    name                 TEXT NOT NULL UNIQUE,
    description          TEXT NOT NULL,
    from_entity_type_id  BIGINT NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    to_entity_type_id    BIGINT NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    created_at           TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Elements (specific records)
CREATE TABLE IF NOT EXISTS elements (
    id             BIGSERIAL PRIMARY KEY,
    name           TEXT NOT NULL,
    entity_type_id BIGINT NOT NULL REFERENCES ontology_entities(id) ON DELETE CASCADE,
    fields         JSONB NOT NULL DEFAULT '{}',
    -- fields structure: { "field_name": { "value": <any>, "description": "<business description>" }, ... }
    created_at     TIMESTAMPTZ DEFAULT NOW()
);

-- 4. Element Relationships (links between specific records)
CREATE TABLE IF NOT EXISTS element_relationships (
    id                   BIGSERIAL PRIMARY KEY,
    from_element_id      BIGINT NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    to_element_id        BIGINT NOT NULL REFERENCES elements(id) ON DELETE CASCADE,
    relationship_type_id BIGINT NOT NULL REFERENCES ontology_relationships(id) ON DELETE CASCADE,
    description          TEXT NOT NULL,
    -- description: mandatory business description of this specific relationship instance
    created_at           TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_elements_entity_type ON elements(entity_type_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_from ON element_relationships(from_element_id);
CREATE INDEX IF NOT EXISTS idx_el_rels_to   ON element_relationships(to_element_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_from ON ontology_relationships(from_entity_type_id);
CREATE INDEX IF NOT EXISTS idx_ont_rels_to   ON ontology_relationships(to_entity_type_id);
