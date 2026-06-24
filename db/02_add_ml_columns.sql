\c spx5

-- Add ML provenance columns to the discrepancies table.
-- IF NOT EXISTS makes this idempotent: safe to run on both fresh and
-- existing databases without error.
ALTER TABLE discrepancies
    ADD COLUMN IF NOT EXISTS ml_model_version VARCHAR(20),
    ADD COLUMN IF NOT EXISTS ml_predicted_at  TIMESTAMPTZ;
