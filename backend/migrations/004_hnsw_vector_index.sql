-- ============================================================
--  Migration 004: Upgrade pgvector index from IVFFlat to HNSW
--  Run in: Supabase Dashboard → SQL Editor → New Query
-- ============================================================
-- Why HNSW:
--   1. No training step or periodic rebuild needed as documents grow.
--   2. Higher recall at sub-10ms approximate nearest neighbor (ANN) latency.
--   3. Consistent search quality regardless of table row count.

-- 1. Drop legacy IVFFlat index (safe if already absent or differently named)
DROP INDEX IF EXISTS document_chunks_embedding_idx;

-- 2. Create HNSW cosine similarity index
CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx
ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- 3. Update single-document vector search RPC to use HNSW ef_search
DROP FUNCTION IF EXISTS match_document_chunks(vector(768), UUID, INT, FLOAT);
DROP FUNCTION IF EXISTS match_document_chunks(vector(768), UUID, INT);

CREATE OR REPLACE FUNCTION match_document_chunks(
    query_embedding    vector(768),
    filter_document_id UUID,
    match_count        INT DEFAULT 5
)
RETURNS TABLE (
    id          UUID,
    document_id UUID,
    content     TEXT,
    similarity  FLOAT
)
LANGUAGE plpgsql VOLATILE
AS $$
BEGIN
    SET LOCAL hnsw.ef_search = 100;

    RETURN QUERY
        SELECT
            dc.id,
            dc.document_id,
            dc.content,
            1 - (dc.embedding <=> query_embedding) AS similarity
        FROM document_chunks dc
        WHERE dc.document_id = filter_document_id
        ORDER BY dc.embedding <=> query_embedding
        LIMIT match_count;
END;
$$;

-- 4. Update multi-document vector search RPC to use HNSW ef_search
DROP FUNCTION IF EXISTS match_document_chunks_multi(vector(768), UUID[], INT);

CREATE OR REPLACE FUNCTION match_document_chunks_multi(
    query_embedding     vector(768),
    filter_document_ids UUID[],
    match_count         INT DEFAULT 8
)
RETURNS TABLE (
    id          UUID,
    document_id UUID,
    file_name   TEXT,
    content     TEXT,
    similarity  FLOAT
)
LANGUAGE plpgsql VOLATILE
AS $$
BEGIN
    SET LOCAL hnsw.ef_search = 100;

    RETURN QUERY
        SELECT
            dc.id,
            dc.document_id,
            d.file_name,
            dc.content,
            1 - (dc.embedding <=> query_embedding) AS similarity
        FROM document_chunks dc
        JOIN documents d ON d.id = dc.document_id
        WHERE dc.document_id = ANY(filter_document_ids)
        ORDER BY dc.embedding <=> query_embedding
        LIMIT match_count;
END;
$$;

-- 5. Update batch vector search RPC to use HNSW ef_search
DROP FUNCTION IF EXISTS match_batch_chunks(vector(768), UUID, INT);

CREATE OR REPLACE FUNCTION match_batch_chunks(
    query_embedding    vector(768),
    filter_batch_id    UUID,
    match_count        INT DEFAULT 8
)
RETURNS TABLE (
    id          UUID,
    document_id UUID,
    batch_id    UUID,
    file_name   TEXT,
    content     TEXT,
    similarity  FLOAT
)
LANGUAGE plpgsql VOLATILE
AS $$
BEGIN
    SET LOCAL hnsw.ef_search = 100;

    RETURN QUERY
        SELECT
            dc.id,
            dc.document_id,
            dc.batch_id,
            d.file_name,
            dc.content,
            1 - (dc.embedding <=> query_embedding) AS similarity
        FROM document_chunks dc
        JOIN documents d ON d.id = dc.document_id
        WHERE dc.batch_id = filter_batch_id
        ORDER BY dc.embedding <=> query_embedding
        LIMIT match_count;
END;
$$;
