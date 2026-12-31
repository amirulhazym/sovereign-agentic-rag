-- Legacy 3.3.0 schema generated from 64521cb, excluding FTS shadow tables
CREATE TABLE collections (
    id VARCHAR(64) NOT NULL,
    name VARCHAR(128) NOT NULL,
    description TEXT NOT NULL,
    is_seeded BOOLEAN NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (id)
);
CREATE TABLE execution_traces (
    trace_id VARCHAR(128) NOT NULL,
    message_id VARCHAR(128) NOT NULL,
    session_id VARCHAR(128) NOT NULL,
    collection_id VARCHAR(64) NOT NULL,
    visitor_id VARCHAR(64) NOT NULL,
    question TEXT NOT NULL,
    inference_mode VARCHAR(24) NOT NULL,
    attempts_json TEXT NOT NULL,
    rewritten_queries_json TEXT NOT NULL,
    reranker_candidates_json TEXT NOT NULL,
    grader_verdict TEXT NOT NULL,
    ttft_ms INTEGER NOT NULL,
    total_latency_ms INTEGER NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cache_hit_tokens INTEGER NOT NULL,
    refusal_triggered BOOLEAN NOT NULL,
    citation_count INTEGER NOT NULL,
    intent_route VARCHAR(32) NOT NULL,
    searched_collections_json TEXT NOT NULL,
    fallback_applied BOOLEAN NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (trace_id)
);
CREATE TABLE rate_limit_events (
    id INTEGER NOT NULL,
    event_type VARCHAR(24) NOT NULL,
    client_ip VARCHAR(64) NOT NULL,
    created_at_epoch FLOAT NOT NULL,
    cost_usd FLOAT NOT NULL,
    request_ref VARCHAR(64) NOT NULL,
    settled BOOLEAN NOT NULL,
    PRIMARY KEY (id)
);
CREATE TABLE documents (
    doc_id VARCHAR(128) NOT NULL,
    collection_id VARCHAR(64) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    doc_type VARCHAR(16) NOT NULL,
    language VARCHAR(16) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    status VARCHAR(24) NOT NULL,
    error_message TEXT,
    created_at DATETIME NOT NULL,
    updated_at DATETIME NOT NULL,
    PRIMARY KEY (doc_id),
    CONSTRAINT uq_collection_content_hash UNIQUE (collection_id, content_hash),
    FOREIGN KEY(collection_id) REFERENCES collections (id) ON DELETE CASCADE
);
CREATE TABLE chat_sessions (
    session_id VARCHAR(128) NOT NULL,
    collection_id VARCHAR(64),
    visitor_id VARCHAR(64) NOT NULL,
    title VARCHAR(255) NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (session_id),
    FOREIGN KEY(collection_id) REFERENCES collections (id) ON DELETE SET NULL
);
CREATE TABLE upload_jobs (
    doc_id VARCHAR(128) NOT NULL,
    revision VARCHAR NOT NULL,
    payload BLOB,
    attempt INTEGER NOT NULL,
    lease VARCHAR NOT NULL,
    due DOUBLE NOT NULL,
    stage VARCHAR NOT NULL,
    error VARCHAR NOT NULL,
    created DOUBLE NOT NULL,
    PRIMARY KEY (doc_id),
    FOREIGN KEY(doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);
CREATE TABLE parent_chunks (
    parent_id VARCHAR(128) NOT NULL,
    doc_id VARCHAR(128) NOT NULL,
    collection_id VARCHAR(64) NOT NULL,
    filename VARCHAR(255) NOT NULL,
    page_number INTEGER NOT NULL,
    section_header VARCHAR(255) NOT NULL,
    breadcrumb VARCHAR(512) NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    PRIMARY KEY (parent_id),
    FOREIGN KEY(doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);
CREATE TABLE tabular_datasets (
    table_id VARCHAR(128) NOT NULL,
    doc_id VARCHAR(128) NOT NULL,
    collection_id VARCHAR(64) NOT NULL,
    table_name VARCHAR(255) NOT NULL,
    columns_json TEXT NOT NULL,
    rows_json TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (table_id),
    FOREIGN KEY(doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);
CREATE TABLE chat_messages (
    message_id VARCHAR(128) NOT NULL,
    session_id VARCHAR(128) NOT NULL,
    role VARCHAR(16) NOT NULL,
    content TEXT NOT NULL,
    inference_mode VARCHAR(24) NOT NULL,
    citations_json TEXT NOT NULL,
    agent_trace_json TEXT NOT NULL,
    cache_hit_tokens INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL,
    response_provenance VARCHAR(32) NOT NULL,
    source_message_id VARCHAR(128),
    segments_json TEXT NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (message_id),
    FOREIGN KEY(session_id) REFERENCES chat_sessions (session_id) ON DELETE CASCADE
);
CREATE TABLE message_feedback (
    feedback_id VARCHAR(128) NOT NULL,
    message_id VARCHAR(128) NOT NULL,
    session_id VARCHAR(128) NOT NULL,
    rating VARCHAR(8) NOT NULL,
    comment TEXT NOT NULL,
    created_at DATETIME NOT NULL,
    PRIMARY KEY (feedback_id),
    FOREIGN KEY(message_id) REFERENCES chat_messages (message_id) ON DELETE CASCADE
);
CREATE TABLE schema_migrations (version VARCHAR(64) PRIMARY KEY, applied_at TEXT NOT NULL);
