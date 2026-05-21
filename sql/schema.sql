CREATE TABLE IF NOT EXISTS runs (
    run_id UUID PRIMARY KEY,
    question TEXT NOT NULL,
    sources_json JSONB NOT NULL,
    status VARCHAR(50) NOT NULL,
    current_step VARCHAR(50) NOT NULL,
    state_json JSONB NOT NULL,
    artifact_markdown TEXT,
    error TEXT,
    owner_id TEXT,
    reviewer_id TEXT,
    review_stage VARCHAR(50) NOT NULL DEFAULT 'created',
    provider_mode TEXT NOT NULL DEFAULT 'fake',
    provider_model TEXT NOT NULL DEFAULT 'fake',
    provider_profile TEXT NOT NULL DEFAULT 'deterministic',
    priority VARCHAR(20) NOT NULL DEFAULT 'normal',
    due_at TIMESTAMPTZ,
    owner_submission_note TEXT,
    reviewer_decision_note TEXT,
    submitted_for_review_at TIMESTAMPTZ,
    review_decision_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ
);

ALTER TABLE runs ADD COLUMN IF NOT EXISTS sources_json JSONB;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS state_json JSONB;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS artifact_markdown TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS error TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS owner_id TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS reviewer_id TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS review_stage VARCHAR(50) DEFAULT 'created';
ALTER TABLE runs ADD COLUMN IF NOT EXISTS provider_mode TEXT DEFAULT 'fake';
ALTER TABLE runs ADD COLUMN IF NOT EXISTS provider_model TEXT DEFAULT 'fake';
ALTER TABLE runs ADD COLUMN IF NOT EXISTS provider_profile TEXT DEFAULT 'deterministic';
ALTER TABLE runs ADD COLUMN IF NOT EXISTS priority VARCHAR(20) DEFAULT 'normal';
ALTER TABLE runs ADD COLUMN IF NOT EXISTS due_at TIMESTAMPTZ;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS owner_submission_note TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS reviewer_decision_note TEXT;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS submitted_for_review_at TIMESTAMPTZ;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS review_decision_at TIMESTAMPTZ;
ALTER TABLE runs ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW();
ALTER TABLE runs ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT NOW();
ALTER TABLE runs ADD COLUMN IF NOT EXISTS completed_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS review_decisions (
    decision_id BIGSERIAL PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    approved BOOLEAN NOT NULL,
    actions_json JSONB NOT NULL,
    approved_evidence_ids_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS run_jobs (
    job_id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    job_type VARCHAR(50) NOT NULL,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(50) NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    claimed_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval_results (
    eval_id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    eval_type VARCHAR(50) NOT NULL,
    result_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS artifact_versions (
    version_id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    markdown TEXT NOT NULL,
    section_markdown_json JSONB NOT NULL,
    citation_ids_json JSONB NOT NULL,
    source VARCHAR(50) NOT NULL,
    regenerated_section_id VARCHAR(50),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS run_events (
    event_id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    actor_id TEXT NOT NULL,
    event_type VARCHAR(50) NOT NULL,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS notifications (
    notification_id UUID PRIMARY KEY,
    run_id UUID REFERENCES runs(run_id) ON DELETE CASCADE,
    actor_id TEXT NOT NULL,
    target_actor_id TEXT NOT NULL,
    category VARCHAR(50) NOT NULL,
    channel VARCHAR(50) NOT NULL,
    severity VARCHAR(20) NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    acknowledged_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS portfolio_digests (
    digest_id UUID PRIMARY KEY,
    actor_id TEXT NOT NULL,
    title TEXT NOT NULL,
    markdown TEXT NOT NULL,
    summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS benchmark_snapshots (
    snapshot_id UUID PRIMARY KEY,
    actor_id TEXT NOT NULL,
    title TEXT NOT NULL,
    markdown TEXT NOT NULL,
    rows_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ops_cycle_records (
    cycle_id UUID PRIMARY KEY,
    scope VARCHAR(20) NOT NULL,
    requested_by TEXT NOT NULL,
    actor_id TEXT,
    actor_count INTEGER NOT NULL DEFAULT 0,
    total_notifications INTEGER NOT NULL DEFAULT 0,
    digests_created INTEGER NOT NULL DEFAULT 0,
    benchmarks_exported INTEGER NOT NULL DEFAULT 0,
    results_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ops_anomalies (
    anomaly_id UUID PRIMARY KEY,
    actor_id TEXT NOT NULL,
    severity VARCHAR(20) NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    metric TEXT NOT NULL DEFAULT '',
    current_value DOUBLE PRECISION NOT NULL DEFAULT 0,
    previous_value DOUBLE PRECISION NOT NULL DEFAULT 0,
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    acknowledged_at TIMESTAMPTZ,
    resolution_note TEXT,
    resolved_by TEXT,
    resolved_at TIMESTAMPTZ
);

ALTER TABLE ops_anomalies ADD COLUMN IF NOT EXISTS resolution_note TEXT;
ALTER TABLE ops_anomalies ADD COLUMN IF NOT EXISTS resolved_by TEXT;
ALTER TABLE ops_anomalies ADD COLUMN IF NOT EXISTS resolved_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS sla_policy_overrides (
    override_id UUID PRIMARY KEY,
    actor_id TEXT NOT NULL,
    priority VARCHAR(20) NOT NULL,
    owner_wait_hours DOUBLE PRECISION,
    reviewer_wait_hours DOUBLE PRECISION,
    overdue_critical_hours DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(actor_id, priority)
);

CREATE TABLE IF NOT EXISTS weekly_ops_reports (
    report_id UUID PRIMARY KEY,
    actor_id TEXT NOT NULL,
    title TEXT NOT NULL,
    markdown TEXT NOT NULL,
    summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS prompt_eval_suites (
    suite_id UUID PRIMARY KEY,
    actor_id TEXT NOT NULL,
    provider_mode TEXT NOT NULL,
    provider_model TEXT NOT NULL,
    provider_profile TEXT NOT NULL,
    summaries_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS interview_demo_bundles (
    bundle_id UUID PRIMARY KEY,
    generated_by TEXT NOT NULL,
    title TEXT NOT NULL,
    markdown TEXT NOT NULL,
    artifacts_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS provider_cache_entries (
    cache_key TEXT PRIMARY KEY,
    response_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ,
    last_hit_at TIMESTAMPTZ,
    hit_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS provider_call_records (
    call_id UUID PRIMARY KEY,
    run_id UUID REFERENCES runs(run_id) ON DELETE SET NULL,
    model TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT '',
    operation TEXT NOT NULL DEFAULT '',
    cache_status TEXT NOT NULL,
    duration_ms DOUBLE PRECISION NOT NULL DEFAULT 0,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    estimated_cost_usd DOUBLE PRECISION,
    status TEXT NOT NULL,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS provider_replay_records (
    request_hash TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    provider_profile TEXT NOT NULL DEFAULT '',
    reasoning_effort TEXT NOT NULL DEFAULT '',
    response_text TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    estimated_cost_usd DOUBLE PRECISION,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_hit_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_review_stage ON runs(review_stage, updated_at);
CREATE INDEX IF NOT EXISTS idx_runs_priority_due ON runs(priority, due_at);
CREATE INDEX IF NOT EXISTS idx_review_decisions_run_id ON review_decisions(run_id);
CREATE INDEX IF NOT EXISTS idx_run_jobs_status_available ON run_jobs(status, available_at, created_at);
CREATE INDEX IF NOT EXISTS idx_run_jobs_run_id ON run_jobs(run_id);
CREATE INDEX IF NOT EXISTS idx_eval_results_run_id ON eval_results(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_artifact_versions_run_id ON artifact_versions(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_run_events_run_id ON run_events(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_notifications_target_actor_id ON notifications(target_actor_id, created_at);
CREATE INDEX IF NOT EXISTS idx_portfolio_digests_actor_id ON portfolio_digests(actor_id, created_at);
CREATE INDEX IF NOT EXISTS idx_benchmark_snapshots_actor_id ON benchmark_snapshots(actor_id, created_at);
CREATE INDEX IF NOT EXISTS idx_ops_cycle_records_actor_id ON ops_cycle_records(actor_id, created_at);
CREATE INDEX IF NOT EXISTS idx_ops_anomalies_actor_id ON ops_anomalies(actor_id, created_at);
CREATE INDEX IF NOT EXISTS idx_sla_policy_overrides_actor_id ON sla_policy_overrides(actor_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_weekly_ops_reports_actor_id ON weekly_ops_reports(actor_id, created_at);
CREATE INDEX IF NOT EXISTS idx_prompt_eval_suites_actor_id ON prompt_eval_suites(actor_id, created_at);
CREATE INDEX IF NOT EXISTS idx_interview_demo_bundles_generated_by ON interview_demo_bundles(generated_by, created_at);
CREATE INDEX IF NOT EXISTS idx_provider_cache_last_hit ON provider_cache_entries(last_hit_at);
CREATE INDEX IF NOT EXISTS idx_provider_call_records_run_id ON provider_call_records(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_provider_call_records_grouping ON provider_call_records(model, stage, cache_status);
CREATE INDEX IF NOT EXISTS idx_provider_replay_last_hit ON provider_replay_records(last_hit_at);
