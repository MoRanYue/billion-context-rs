//! SQLite persistence for the host session store.
//!
//! The host used to serialize one JSON snapshot per conversation under the
//! sessions directory and rebuild a startup index by scanning those files.
//! That worked, but every read of the panel (stats, overview) re-parsed the
//! whole index, and a process killed mid-rename could leave a snapshot and its
//! sidecar out of step. This module keeps the same data in one SQLite file:
//! the kernel `State` and message list stay in a `BLOB`, while the counters the
//! panel aggregates live in typed columns so a summary is a single `SUM`.
//!
//! Connections run in WAL mode with `synchronous = NORMAL`. SQLite allows one
//! writer at a time; the pool is capped at four connections and `busy_timeout`
//! absorbs the brief overlap. Snapshots are written in the same statement as
//! their counters, so a crash cannot separate them.

use std::path::Path;
use std::time::Duration;

use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};
use sqlx::{Row, SqlitePool};

/// One persisted conversation, in the shape the store already builds.
///
/// `meta_json` is the serialized host metadata (kernel block counters, fold
/// economics, model/upstream, ...). Keeping it next to the typed columns lets
/// the panel render a row without deserializing the kernel state, while the
/// aggregates below stay queryable in SQL.
pub struct SessionRow {
    pub key: String,
    pub updated_at: i64,
    pub context_limit: i64,
    pub tokens: i64,
    pub requests: i64,
    pub model: Option<String>,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub cache_samples: i64,
    pub context_tokens_total: i64,
    pub context_tokens_total_complete: bool,
    pub context_usage: Option<i64>,
    pub protocol: String,
    pub upstream: String,
    pub blocks: i64,
    pub active_blocks: i64,
    pub tokens_compressed: i64,
    pub gross_saved: i64,
    pub net_saved: i64,
    pub summary_cost: i64,
    pub folded_tokens: i64,
    pub fold_count: i64,
    pub has_fold_data: bool,
    pub meta_json: String,
    pub snapshot: Vec<u8>,
}

/// Aggregates behind `/__bili/stats`, computed by SQLite instead of by walking
/// the in-memory index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub sessions: i64,
    pub requests: i64,
    pub input_tokens: i64,
    pub cached_tokens: i64,
    pub output_tokens: i64,
    pub cache_samples: i64,
    pub context_tokens_total: i64,
    pub context_tokens_total_complete: bool,
    pub tokens: i64,
    pub blocks: i64,
    pub active_blocks: i64,
    pub tokens_compressed: i64,
    pub gross_saved: i64,
    pub net_saved: i64,
    pub summary_cost: i64,
    pub folded_tokens: i64,
    pub fold_count: i64,
    pub snapshot_bytes: i64,
}

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS sessions (
    key                          TEXT PRIMARY KEY NOT NULL,
    updated_at                   INTEGER NOT NULL,
    context_limit                INTEGER NOT NULL,
    tokens                       INTEGER NOT NULL,
    requests                     INTEGER NOT NULL,
    model                        TEXT,
    input_tokens                 INTEGER NOT NULL,
    cached_tokens                INTEGER NOT NULL,
    output_tokens                INTEGER NOT NULL,
    cache_samples                INTEGER NOT NULL,
    context_tokens_total         INTEGER NOT NULL,
    context_tokens_total_complete INTEGER NOT NULL,
    context_usage                INTEGER,
    protocol                     TEXT NOT NULL,
    upstream                     TEXT NOT NULL,
    blocks                       INTEGER NOT NULL,
    active_blocks                INTEGER NOT NULL,
    tokens_compressed            INTEGER NOT NULL,
    gross_saved                  INTEGER NOT NULL,
    net_saved                    INTEGER NOT NULL,
    summary_cost                 INTEGER NOT NULL,
    folded_tokens                INTEGER NOT NULL,
    fold_count                   INTEGER NOT NULL,
    has_fold_data                INTEGER NOT NULL,
    meta_json                    TEXT NOT NULL,
    snapshot                     BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS sessions_updated_at ON sessions(updated_at DESC);
"#;

#[derive(Clone)]
pub struct Db {
    pool: SqlitePool,
}

impl Db {
    /// Open (creating if needed) the database and apply the schema.
    ///
    /// The parent directory is created here because the store hands this
    /// module the same sessions path it used for the JSON snapshots.
    pub async fn open(path: &Path) -> Result<Self, sqlx::Error> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            eprintln!(
                "[billion-context-proxy] cannot create database directory {}: {error}",
                parent.display()
            );
        }
        let options = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .busy_timeout(Duration::from_secs(5))
            .foreign_keys(true);
        let pool = SqlitePoolOptions::new()
            .max_connections(4)
            .acquire_timeout(Duration::from_secs(10))
            .connect_with(options)
            .await?;
        let db = Self { pool };
        db.migrate().await?;
        Ok(db)
    }

    /// A pool over an already-open connection string, for tests.
    #[cfg(test)]
    pub async fn open_in_memory() -> Result<Self, sqlx::Error> {
        let options = SqliteConnectOptions::new().in_memory(true);
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(options)
            .await?;
        let db = Self { pool };
        db.migrate().await?;
        Ok(db)
    }

    async fn migrate(&self) -> Result<(), sqlx::Error> {
        sqlx::query(SCHEMA).execute(&self.pool).await?;
        Ok(())
    }

    /// Insert or replace one conversation and its counters atomically.
    pub async fn upsert(&self, row: &SessionRow) -> Result<(), sqlx::Error> {
        sqlx::query(
            r#"
            INSERT INTO sessions (
                key, updated_at, context_limit, tokens, requests, model,
                input_tokens, cached_tokens, output_tokens, cache_samples,
                context_tokens_total, context_tokens_total_complete,
                context_usage, protocol, upstream, blocks, active_blocks,
                tokens_compressed, gross_saved, net_saved, summary_cost,
                folded_tokens, fold_count, has_fold_data, meta_json, snapshot
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14,
                ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26
            )
            ON CONFLICT(key) DO UPDATE SET
                updated_at = excluded.updated_at,
                context_limit = excluded.context_limit,
                tokens = excluded.tokens,
                requests = excluded.requests,
                model = excluded.model,
                input_tokens = excluded.input_tokens,
                cached_tokens = excluded.cached_tokens,
                output_tokens = excluded.output_tokens,
                cache_samples = excluded.cache_samples,
                context_tokens_total = excluded.context_tokens_total,
                context_tokens_total_complete = excluded.context_tokens_total_complete,
                context_usage = excluded.context_usage,
                protocol = excluded.protocol,
                upstream = excluded.upstream,
                blocks = excluded.blocks,
                active_blocks = excluded.active_blocks,
                tokens_compressed = excluded.tokens_compressed,
                gross_saved = excluded.gross_saved,
                net_saved = excluded.net_saved,
                summary_cost = excluded.summary_cost,
                folded_tokens = excluded.folded_tokens,
                fold_count = excluded.fold_count,
                has_fold_data = excluded.has_fold_data,
                meta_json = excluded.meta_json,
                snapshot = excluded.snapshot
            "#,
        )
        .bind(&row.key)
        .bind(row.updated_at)
        .bind(row.context_limit)
        .bind(row.tokens)
        .bind(row.requests)
        .bind(row.model.as_deref())
        .bind(row.input_tokens)
        .bind(row.cached_tokens)
        .bind(row.output_tokens)
        .bind(row.cache_samples)
        .bind(row.context_tokens_total)
        .bind(i64::from(row.context_tokens_total_complete))
        .bind(row.context_usage)
        .bind(&row.protocol)
        .bind(&row.upstream)
        .bind(row.blocks)
        .bind(row.active_blocks)
        .bind(row.tokens_compressed)
        .bind(row.gross_saved)
        .bind(row.net_saved)
        .bind(row.summary_cost)
        .bind(row.folded_tokens)
        .bind(row.fold_count)
        .bind(i64::from(row.has_fold_data))
        .bind(&row.meta_json)
        .bind(row.snapshot.as_slice())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Every persisted metadata document, unordered (the caller sorts).
    pub async fn meta_json_all(&self) -> Result<Vec<String>, sqlx::Error> {
        let rows = sqlx::query("SELECT meta_json FROM sessions")
            .fetch_all(&self.pool)
            .await?;
        Ok(rows
            .into_iter()
            .filter_map(|row| row.try_get::<String, _>("meta_json").ok())
            .collect())
    }

    /// The newest `limit` metadata documents, for the overview panel.
    #[allow(dead_code, reason = "database API surface for host tooling")]
    pub async fn meta_json_page(&self, limit: i64) -> Result<Vec<String>, sqlx::Error> {
        let rows = sqlx::query("SELECT meta_json FROM sessions ORDER BY updated_at DESC LIMIT ?1")
            .bind(limit)
            .fetch_all(&self.pool)
            .await?;
        Ok(rows
            .into_iter()
            .filter_map(|row| row.try_get::<String, _>("meta_json").ok())
            .collect())
    }

    pub async fn snapshot(&self, key: &str) -> Result<Option<Vec<u8>>, sqlx::Error> {
        let row = sqlx::query("SELECT snapshot FROM sessions WHERE key = ?1")
            .bind(key)
            .fetch_optional(&self.pool)
            .await?;
        match row {
            Some(row) => Ok(Some(row.try_get::<Vec<u8>, _>("snapshot")?)),
            None => Ok(None),
        }
    }

    #[allow(dead_code, reason = "database API surface for host tooling")]
    pub async fn delete(&self, key: &str) -> Result<(), sqlx::Error> {
        sqlx::query("DELETE FROM sessions WHERE key = ?1")
            .bind(key)
            .execute(&self.pool)
            .await?;
        Ok(())
    }

    #[allow(dead_code, reason = "database API surface for host tooling")]
    pub async fn count(&self) -> Result<i64, sqlx::Error> {
        let row = sqlx::query("SELECT COUNT(*) AS n FROM sessions")
            .fetch_one(&self.pool)
            .await?;
        row.try_get::<i64, _>("n")
    }

    /// Sum the counters the panel needs. `COALESCE` keeps an empty database at
    /// zero instead of `NULL`; `MIN` on the completeness flag answers "is the
    /// cache-hit history complete for every session?".
    pub async fn totals(&self) -> Result<Totals, sqlx::Error> {
        let row = sqlx::query(
            r#"
            SELECT
                COUNT(*)                                   AS sessions,
                COALESCE(SUM(requests), 0)                 AS requests,
                COALESCE(SUM(input_tokens), 0)             AS input_tokens,
                COALESCE(SUM(cached_tokens), 0)            AS cached_tokens,
                COALESCE(SUM(output_tokens), 0)            AS output_tokens,
                COALESCE(SUM(cache_samples), 0)            AS cache_samples,
                COALESCE(SUM(context_tokens_total), 0)     AS context_tokens_total,
                COALESCE(MIN(context_tokens_total_complete), 1) AS complete,
                COALESCE(SUM(tokens), 0)                   AS tokens,
                COALESCE(SUM(blocks), 0)                   AS blocks,
                COALESCE(SUM(active_blocks), 0)            AS active_blocks,
                COALESCE(SUM(tokens_compressed), 0)        AS tokens_compressed,
                COALESCE(SUM(gross_saved), 0)              AS gross_saved,
                COALESCE(SUM(net_saved), 0)                AS net_saved,
                COALESCE(SUM(summary_cost), 0)             AS summary_cost,
                COALESCE(SUM(folded_tokens), 0)            AS folded_tokens,
                COALESCE(SUM(fold_count), 0)               AS fold_count,
                COALESCE(SUM(LENGTH(snapshot)), 0)         AS snapshot_bytes
            FROM sessions
            "#,
        )
        .fetch_one(&self.pool)
        .await?;
        Ok(Totals {
            sessions: row.try_get("sessions")?,
            requests: row.try_get("requests")?,
            input_tokens: row.try_get("input_tokens")?,
            cached_tokens: row.try_get("cached_tokens")?,
            output_tokens: row.try_get("output_tokens")?,
            cache_samples: row.try_get("cache_samples")?,
            context_tokens_total: row.try_get("context_tokens_total")?,
            context_tokens_total_complete: row.try_get::<i64, _>("complete")? != 0,
            tokens: row.try_get("tokens")?,
            blocks: row.try_get("blocks")?,
            active_blocks: row.try_get("active_blocks")?,
            tokens_compressed: row.try_get("tokens_compressed")?,
            gross_saved: row.try_get("gross_saved")?,
            net_saved: row.try_get("net_saved")?,
            summary_cost: row.try_get("summary_cost")?,
            folded_tokens: row.try_get("folded_tokens")?,
            fold_count: row.try_get("fold_count")?,
            snapshot_bytes: row.try_get("snapshot_bytes")?,
        })
    }

    /// Run `PRAGMA wal_checkpoint(TRUNCATE)`; used by the tests to prove the
    /// database is self-contained and by shutdown to keep the `-wal` file small.
    #[allow(dead_code, reason = "database API surface for host tooling")]
    pub async fn checkpoint(&self) -> Result<(), sqlx::Error> {
        sqlx::query("PRAGMA wal_checkpoint(TRUNCATE)")
            .execute(&self.pool)
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(key: &str, requests: i64) -> SessionRow {
        SessionRow {
            key: key.to_string(),
            updated_at: 1,
            context_limit: 200_000,
            tokens: 10,
            requests,
            model: Some("deepseek/deepseek-v4.1-flash".to_string()),
            input_tokens: 100,
            cached_tokens: 40,
            output_tokens: 5,
            cache_samples: 1,
            context_tokens_total: 100,
            context_tokens_total_complete: true,
            context_usage: Some(100),
            protocol: "openai".to_string(),
            upstream: "api.commandcode.ai".to_string(),
            blocks: 2,
            active_blocks: 1,
            tokens_compressed: 0,
            gross_saved: 0,
            net_saved: 0,
            summary_cost: 0,
            folded_tokens: 0,
            fold_count: 0,
            has_fold_data: false,
            meta_json: format!(r#"{{"key":"{key}"}}"#),
            snapshot: b"{\"state\":{}}".to_vec(),
        }
    }

    #[tokio::test]
    async fn upsert_roundtrips_and_replaces() {
        let db = Db::open_in_memory().await.unwrap();
        db.upsert(&row("a", 1)).await.unwrap();
        assert_eq!(db.count().await.unwrap(), 1);
        let snapshot = db.snapshot("a").await.unwrap().unwrap();
        assert_eq!(snapshot, b"{\"state\":{}}");

        db.upsert(&row("a", 2)).await.unwrap();
        assert_eq!(db.count().await.unwrap(), 1);
        let totals = db.totals().await.unwrap();
        assert_eq!(totals.sessions, 1);
        assert_eq!(totals.requests, 2);
    }

    #[tokio::test]
    async fn totals_sum_across_sessions_and_keep_completeness() {
        let db = Db::open_in_memory().await.unwrap();
        db.upsert(&row("a", 1)).await.unwrap();
        let mut incomplete = row("b", 3);
        incomplete.context_tokens_total_complete = false;
        db.upsert(&incomplete).await.unwrap();

        let totals = db.totals().await.unwrap();
        assert_eq!(totals.sessions, 2);
        assert_eq!(totals.requests, 4);
        assert_eq!(totals.input_tokens, 200);
        assert_eq!(totals.cached_tokens, 80);
        // One incomplete session makes the aggregate history incomplete.
        assert!(!totals.context_tokens_total_complete);
    }

    #[tokio::test]
    async fn meta_page_is_newest_first() {
        let db = Db::open_in_memory().await.unwrap();
        let mut old = row("old", 1);
        old.updated_at = 10;
        old.meta_json = r#"{"key":"old"}"#.to_string();
        let mut new = row("new", 1);
        new.updated_at = 20;
        new.meta_json = r#"{"key":"new"}"#.to_string();
        db.upsert(&old).await.unwrap();
        db.upsert(&new).await.unwrap();
        let page = db.meta_json_page(10).await.unwrap();
        assert_eq!(page.first().map(String::as_str), Some(r#"{"key":"new"}"#));
    }

    #[tokio::test]
    async fn delete_removes_the_row() {
        let db = Db::open_in_memory().await.unwrap();
        db.upsert(&row("gone", 1)).await.unwrap();
        db.delete("gone").await.unwrap();
        assert_eq!(db.count().await.unwrap(), 0);
        assert!(db.snapshot("gone").await.unwrap().is_none());
    }
}
