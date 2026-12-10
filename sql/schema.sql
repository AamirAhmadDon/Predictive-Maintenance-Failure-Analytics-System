
-- ============================================================
-- Predictive Maintenance & Failure Analytics System
-- Sprint 4: PostgreSQL Schema
-- ============================================================

-- 1. Dataset imports
CREATE TABLE IF NOT EXISTS dataset_imports (
    dataset_import_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_name VARCHAR(150) NOT NULL,
    source_path TEXT NOT NULL,
    sha256 CHAR(64) NOT NULL UNIQUE,
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    imported_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 2. Machine sensor readings
CREATE TABLE IF NOT EXISTS machine_readings (
    reading_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    dataset_import_id BIGINT NOT NULL
        REFERENCES dataset_imports(dataset_import_id),

    source_record_index INTEGER NOT NULL
        CHECK (source_record_index >= 0),

    product_type VARCHAR(10) NOT NULL,

    air_temperature DOUBLE PRECISION NOT NULL,
    process_temperature DOUBLE PRECISION NOT NULL,
    rotational_speed INTEGER NOT NULL,
    torque DOUBLE PRECISION NOT NULL,
    tool_wear INTEGER NOT NULL,

    actual_failure SMALLINT NOT NULL
        CHECK (actual_failure IN (0, 1)),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (dataset_import_id, source_record_index)
);

-- 3. Machine learning model executions
CREATE TABLE IF NOT EXISTS model_runs (
    model_run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    model_run_key VARCHAR(255) NOT NULL UNIQUE,

    model_name VARCHAR(100) NOT NULL,
    model_version VARCHAR(100),

    training_date TIMESTAMPTZ,
    random_state INTEGER,
    classification_threshold DOUBLE PRECISION
        CHECK (
            classification_threshold IS NULL
            OR classification_threshold BETWEEN 0 AND 1
        ),

    cv_average_precision DOUBLE PRECISION,

    training_rows INTEGER CHECK (training_rows >= 0),
    test_rows INTEGER CHECK (test_rows >= 0),

    evaluation_metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. Individual failure predictions
CREATE TABLE IF NOT EXISTS failure_predictions (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    reading_id BIGINT NOT NULL
        REFERENCES machine_readings(reading_id),

    model_run_id BIGINT NOT NULL
        REFERENCES model_runs(model_run_id),

    predicted_failure SMALLINT NOT NULL
        CHECK (predicted_failure IN (0, 1)),

    predicted_probability DOUBLE PRECISION NOT NULL
        CHECK (predicted_probability BETWEEN 0 AND 1),

    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (reading_id, model_run_id)
);

-- ============================================================
-- Indexes for common analytical queries
-- ============================================================

CREATE INDEX IF NOT EXISTS idx_machine_readings_failure
    ON machine_readings(actual_failure);

CREATE INDEX IF NOT EXISTS idx_machine_readings_product_type
    ON machine_readings(product_type);

CREATE INDEX IF NOT EXISTS idx_failure_predictions_probability
    ON failure_predictions(predicted_probability DESC);

CREATE INDEX IF NOT EXISTS idx_failure_predictions_model_run
    ON failure_predictions(model_run_id);

CREATE INDEX IF NOT EXISTS idx_model_runs_name
    ON model_runs(model_name);
