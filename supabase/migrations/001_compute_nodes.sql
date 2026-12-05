-- WISDOM Distributed Compute Nodes Registry
-- Run in Supabase SQL editor. Only the backend (service_role) may read/write this table.
-- Never embed service_role keys in Kaggle, Lightning, or Termux workers.

CREATE TABLE IF NOT EXISTS public.compute_nodes (
    node_id              TEXT PRIMARY KEY,
    node_type            TEXT NOT NULL CHECK (node_type IN ('kaggle', 'lightning', 'termux', 'custom')),
    base_url             TEXT NOT NULL,
    model_id             TEXT NOT NULL,
    task_types           JSONB NOT NULL DEFAULT '["default"]'::jsonb,
    inference_token      TEXT NOT NULL,
    heartbeat_token_hash TEXT NOT NULL,
    max_context          INTEGER NOT NULL DEFAULT 8192,
    priority_weight      INTEGER NOT NULL DEFAULT 0,
    registered_at        DOUBLE PRECISION NOT NULL,
    last_heartbeat       DOUBLE PRECISION NOT NULL,
    expires_at           DOUBLE PRECISION NOT NULL,
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_compute_nodes_expires_at
    ON public.compute_nodes (expires_at);

ALTER TABLE public.compute_nodes ENABLE ROW LEVEL SECURITY;

-- Intentionally define NO anon/authenticated policies:
-- anon keys cannot list, register, or hijack compute nodes or read inference_token.
-- Only Supabase service_role (held solely by the WISDOM backend) bypasses RLS.
