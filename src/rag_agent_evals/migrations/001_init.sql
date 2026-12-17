-- pgvector schema. {dim} is substituted by PgVectorStore.migrate() (384 for multilingual-e5-small).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    chunker   text NOT NULL,
    id        text NOT NULL,
    doc_id    text NOT NULL,
    title     text NOT NULL,
    body      text NOT NULL,
    embedding vector({dim}) NOT NULL,
    PRIMARY KEY (chunker, id)
);

-- Approximate nearest neighbours, cosine distance (embeddings are L2-normalised).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
