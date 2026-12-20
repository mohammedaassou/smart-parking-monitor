-- Smart Parking PostgreSQL Schema (matching docs/images/8_1_er_diagram.png)

CREATE TABLE IF NOT EXISTS parkings (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    source_type VARCHAR(20) NOT NULL DEFAULT 'mp4',
    source_uri TEXT NOT NULL DEFAULT '/data/videos/default/sample.mp4',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS spots (
    id SERIAL PRIMARY KEY,
    parking_id INT NOT NULL REFERENCES parkings(id) ON DELETE CASCADE,
    spot_id VARCHAR(32) NOT NULL,
    polygon_json JSONB NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    CONSTRAINT uk_parking_spot UNIQUE (parking_id, spot_id)
);

CREATE TABLE IF NOT EXISTS observations (
    id BIGSERIAL PRIMARY KEY,
    spot_pk INT NOT NULL REFERENCES spots(id) ON DELETE CASCADE,
    session_id UUID NOT NULL,
    state VARCHAR(16) NOT NULL CHECK (state IN ('occupied', 'vacant', 'unknown')),
    confidence DOUBLE PRECISION,
    video_time_sec DOUBLE PRECISION,
    observed_at TIMESTAMPTZ NOT NULL,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_obs_spot_time
    ON observations (spot_pk, observed_at DESC);

CREATE TABLE IF NOT EXISTS alert_rules (
    id SERIAL PRIMARY KEY,
    parking_id INT NOT NULL REFERENCES parkings(id) ON DELETE CASCADE,
    threshold_pct INT NOT NULL DEFAULT 90 CHECK (threshold_pct BETWEEN 1 AND 100),
    hold_seconds INT NOT NULL DEFAULT 10 CHECK (hold_seconds >= 0),
    reactivation_pct INT NOT NULL DEFAULT 80 CHECK (reactivation_pct BETWEEN 0 AND 99),
    recipient_email VARCHAR(255) NOT NULL,
    is_armed BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS alert_events (
    id BIGSERIAL PRIMARY KEY,
    rule_id INT NOT NULL REFERENCES alert_rules(id) ON DELETE CASCADE,
    occupancy_pct DOUBLE PRECISION NOT NULL,
    channel VARCHAR(32) NOT NULL CHECK (channel IN ('resend', 'in_app')),
    status VARCHAR(32) NOT NULL,
    triggered_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS admin_users (
    id SERIAL PRIMARY KEY,
    username VARCHAR(64) NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role VARCHAR(20) NOT NULL DEFAULT 'admin',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Seed default parking & alert rule for immediate V1/V2 startup
INSERT INTO parkings (id, name, source_type, source_uri)
VALUES (1, 'Parking Principal', 'mp4', '/data/videos/default/sample.mp4')
ON CONFLICT DO NOTHING;

INSERT INTO alert_rules (id, parking_id, threshold_pct, hold_seconds, reactivation_pct, recipient_email, is_armed)
VALUES (1, 1, 90, 10, 80, 'manager@example.com', TRUE)
ON CONFLICT DO NOTHING;

SELECT setval('parkings_id_seq', COALESCE((SELECT MAX(id) FROM parkings), 1));
SELECT setval('alert_rules_id_seq', COALESCE((SELECT MAX(id) FROM alert_rules), 1));
