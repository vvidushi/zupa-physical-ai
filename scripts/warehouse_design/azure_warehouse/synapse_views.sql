-- Azure Synapse Serverless SQL views for ZUPA Parquet Warehouse (release: dev-v1)
-- Cost: $5 / TB scanned (queries only compact Parquet indexes, never video/npz shards).
-- Replace <STORAGE_ACCOUNT> with your Azure Storage Account name before running.

CREATE DATABASE IF NOT EXISTS zupa_warehouse;
GO
USE zupa_warehouse;
GO

-- Scoped external data source pointing ONLY at the team-dev container (never eval-private).
IF NOT EXISTS (SELECT * FROM sys.external_data_sources WHERE name = 'ZupaDev')
BEGIN
    CREATE EXTERNAL DATA SOURCE ZupaDev
    WITH (
        LOCATION = 'https://<STORAGE_ACCOUNT>.blob.core.windows.net/team-dev'
    );
END;
GO

-- 1. Episode catalog view
CREATE OR ALTER VIEW dbo.v_dev_v1_episodes AS
SELECT *
FROM OPENROWSET(
    BULK 'releases/dev-v1/catalog/episode.parquet',
    DATA_SOURCE = 'ZupaDev',
    FORMAT = 'PARQUET'
) AS rows;
GO

-- 2. M1 (ACT) + M2 (Diffusion) shared policy_pairs feed
CREATE OR ALTER VIEW dbo.v_dev_v1_policy_pairs AS
SELECT *
FROM OPENROWSET(
    BULK 'releases/dev-v1/*/policy_pairs/*.parquet',
    DATA_SOURCE = 'ZupaDev',
    FORMAT = 'PARQUET'
) AS rows;
GO

-- 3. M3 (Video -> DSL -> Skills) visual_programs & skill_steps feeds
CREATE OR ALTER VIEW dbo.v_dev_v1_visual_programs AS
SELECT *
FROM OPENROWSET(
    BULK 'releases/dev-v1/*/visual_programs/*.parquet',
    DATA_SOURCE = 'ZupaDev',
    FORMAT = 'PARQUET'
) AS rows;
GO

CREATE OR ALTER VIEW dbo.v_dev_v1_skill_steps AS
SELECT *
FROM OPENROWSET(
    BULK 'releases/dev-v1/*/skill_steps/*.parquet',
    DATA_SOURCE = 'ZupaDev',
    FORMAT = 'PARQUET'
) AS rows;
GO

-- 4. M4 (World Model + MPC) dynamics feed
CREATE OR ALTER VIEW dbo.v_dev_v1_dynamics AS
SELECT *
FROM OPENROWSET(
    BULK 'releases/dev-v1/*/dynamics/*.parquet',
    DATA_SOURCE = 'ZupaDev',
    FORMAT = 'PARQUET'
) AS rows;
GO

-- 5. Staging QC / quarantine audit view
CREATE OR ALTER VIEW dbo.v_staging_ingest_events AS
SELECT *
FROM OPENROWSET(
    BULK 'staging/*/*/ingest_event.parquet',
    DATA_SOURCE = 'ZupaDev',
    FORMAT = 'PARQUET'
) AS rows;
GO

-- Example coverage audit query (distinct demos & executions by split):
-- SELECT split,
--        COUNT(DISTINCT demo_episode_id) AS distinct_demos,
--        COUNT(DISTINCT exec_episode_id) AS distinct_executions,
--        COUNT(*) AS total_pairs
-- FROM dbo.v_dev_v1_policy_pairs
-- GROUP BY split;
