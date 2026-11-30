use crate::matcher::EmitterMatcher;
use crate::types::{EmitterSignature, FEATURE_DIM};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use std::path::Path;
use std::time::Duration;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DbError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("serialization error: {0}")]
    Bincode(#[from] bincode::Error),
    #[error("emitter not found: {0}")]
    EmitterNotFound(i64),
    #[error("invalid signature vector dimension: expected {expected}, got {actual}")]
    InvalidDim { expected: usize, actual: usize },
}

#[derive(Clone, Debug)]
pub struct ObservationRecord {
    pub id: i64,
    pub emitter_id: i64,
    pub captured_at_ms: i64,
    pub center_freq_hz: f64,
    pub sample_rate_hz: f64,
    pub snr_db: f64,
    pub cfo_hz: f64,
    pub mahalanobis_dist: Option<f64>,
    pub cosine_sim: Option<f64>,
    pub feature_vec: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct EmitterSummary {
    pub id: i64,
    pub label: Option<String>,
    pub created_at_ms: i64,
    pub last_seen_ms: i64,
    pub observation_count: u64,
    pub cfo_hz_mean: f64,
    pub iq_gain_db_mean: f64,
    pub iq_skew_rad_mean: f64,
}

pub struct SignatureDb {
    conn: Connection,
}

impl SignatureDb {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, DbError> {
        let conn = Connection::open(path)?;
        Self::init_conn(conn)
    }

    pub fn open_in_memory() -> Result<Self, DbError> {
        let conn = Connection::open_in_memory()?;
        Self::init_conn(conn)
    }

    fn init_conn(conn: Connection) -> Result<Self, DbError> {
        conn.busy_timeout(Duration::from_millis(5000))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16384;
             CREATE TABLE IF NOT EXISTS emitters (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 label TEXT,
                 created_at_ms INTEGER NOT NULL,
                 last_seen_ms INTEGER NOT NULL,
                 observation_count INTEGER NOT NULL DEFAULT 0,
                 cfo_hz_mean REAL NOT NULL,
                 iq_gain_db_mean REAL NOT NULL,
                 iq_skew_rad_mean REAL NOT NULL,
                 feature_mean_blob BLOB NOT NULL,
                 inv_cov_blob BLOB NOT NULL
             );
             CREATE TABLE IF NOT EXISTS observations (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 emitter_id INTEGER NOT NULL REFERENCES emitters(id) ON DELETE CASCADE,
                 captured_at_ms INTEGER NOT NULL,
                 center_freq_hz REAL NOT NULL,
                 sample_rate_hz REAL NOT NULL,
                 snr_db REAL NOT NULL,
                 cfo_hz REAL NOT NULL,
                 mahalanobis_dist REAL,
                 cosine_sim REAL,
                 feature_vec_blob BLOB NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_observations_emitter_time
                 ON observations(emitter_id, captured_at_ms);",
        )?;
        Ok(Self { conn })
    }

    pub fn load_all_emitters(&self) -> Result<Vec<EmitterSignature>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, label, last_seen_ms, observation_count, cfo_hz_mean,
                    iq_gain_db_mean, iq_skew_rad_mean, feature_mean_blob, inv_cov_blob
             FROM emitters
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            let id: i64 = row.get(0)?;
            let label: Option<String> = row.get(1)?;
            let last_seen_unix_ms: i64 = row.get(2)?;
            let sample_count: i64 = row.get(3)?;
            let cfo_hz_mean: f64 = row.get(4)?;
            let iq_gain_db_mean: f64 = row.get(5)?;
            let iq_skew_rad_mean: f64 = row.get(6)?;
            let mean_blob: Vec<u8> = row.get(7)?;
            let inv_blob: Vec<u8> = row.get(8)?;
            Ok((
                id,
                label,
                last_seen_unix_ms,
                sample_count,
                cfo_hz_mean,
                iq_gain_db_mean,
                iq_skew_rad_mean,
                mean_blob,
                inv_blob,
            ))
        })?;
        let mut out = Vec::new();
        for item in rows {
            let (
                id,
                label,
                last_seen_unix_ms,
                sample_count,
                cfo_hz_mean,
                iq_gain_db_mean,
                iq_skew_rad_mean,
                mean_blob,
                inv_blob,
            ) = item?;
            let feature_mean: Vec<f64> = bincode::deserialize(&mean_blob)?;
            let inv_cov_matrix: Vec<f64> = bincode::deserialize(&inv_blob)?;
            let dim = feature_mean.len().max(FEATURE_DIM);
            let cov_matrix = EmitterMatcher::recover_cov_from_precision(&inv_cov_matrix, dim, 1e-4);
            out.push(EmitterSignature {
                emitter_id: id,
                label,
                feature_mean,
                inv_cov_matrix,
                cov_matrix,
                sample_count: sample_count.max(0) as u64,
                cfo_hz_mean,
                iq_gain_db_mean,
                iq_skew_rad_mean,
                last_seen_unix_ms,
            });
        }
        Ok(out)
    }

    pub fn insert_emitter(&mut self, sig: &EmitterSignature) -> Result<i64, DbError> {
        if sig.feature_mean.is_empty() {
            return Err(DbError::InvalidDim {
                expected: FEATURE_DIM,
                actual: 0,
            });
        }
        let mean_blob = bincode::serialize(&sig.feature_mean)?;
        let inv_blob = bincode::serialize(&sig.inv_cov_matrix)?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO emitters (
                label, created_at_ms, last_seen_ms, observation_count,
                cfo_hz_mean, iq_gain_db_mean, iq_skew_rad_mean,
                feature_mean_blob, inv_cov_blob
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                sig.label,
                sig.last_seen_unix_ms,
                sig.last_seen_unix_ms,
                sig.sample_count as i64,
                sig.cfo_hz_mean,
                sig.iq_gain_db_mean,
                sig.iq_skew_rad_mean,
                mean_blob,
                inv_blob,
            ],
        )?;
        let id = tx.last_insert_rowid();
        tx.commit()?;
        Ok(id)
    }

    pub fn find_emitter_id_by_label(&self, label: &str) -> Result<Option<i64>, DbError> {
        let id = self
            .conn
            .query_row(
                "SELECT id FROM emitters WHERE label = ?1 ORDER BY id ASC LIMIT 1",
                params![label],
                |r| r.get(0),
            )
            .optional()?;
        Ok(id)
    }

    pub fn record_observation_and_update(
        &mut self,
        updated_sig: &EmitterSignature,
        captured_at_ms: i64,
        center_freq_hz: f64,
        sample_rate_hz: f64,
        snr_db: f64,
        cfo_hz: f64,
        mahalanobis_dist: Option<f64>,
        cosine_sim: Option<f64>,
        feature_vec: &[f64],
    ) -> Result<i64, DbError> {
        let mean_blob = bincode::serialize(&updated_sig.feature_mean)?;
        let inv_blob = bincode::serialize(&updated_sig.inv_cov_matrix)?;
        let feat_blob = bincode::serialize(feature_vec)?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            "UPDATE emitters
             SET last_seen_ms = ?1,
                 observation_count = ?2,
                 cfo_hz_mean = ?3,
                 iq_gain_db_mean = ?4,
                 iq_skew_rad_mean = ?5,
                 feature_mean_blob = ?6,
                 inv_cov_blob = ?7
             WHERE id = ?8",
            params![
                updated_sig.last_seen_unix_ms,
                updated_sig.sample_count as i64,
                updated_sig.cfo_hz_mean,
                updated_sig.iq_gain_db_mean,
                updated_sig.iq_skew_rad_mean,
                mean_blob,
                inv_blob,
                updated_sig.emitter_id,
            ],
        )?;
        if changed == 0 {
            return Err(DbError::EmitterNotFound(updated_sig.emitter_id));
        }
        tx.execute(
            "INSERT INTO observations (
                emitter_id, captured_at_ms, center_freq_hz, sample_rate_hz,
                snr_db, cfo_hz, mahalanobis_dist, cosine_sim, feature_vec_blob
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                updated_sig.emitter_id,
                captured_at_ms,
                center_freq_hz,
                sample_rate_hz,
                snr_db,
                cfo_hz,
                mahalanobis_dist,
                cosine_sim,
                feat_blob,
            ],
        )?;
        let obs_id = tx.last_insert_rowid();
        tx.commit()?;
        Ok(obs_id)
    }

    pub fn list_emitters(&self) -> Result<Vec<EmitterSummary>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, label, created_at_ms, last_seen_ms, observation_count,
                    cfo_hz_mean, iq_gain_db_mean, iq_skew_rad_mean
             FROM emitters
             ORDER BY observation_count DESC, id ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            let count: i64 = row.get(4)?;
            Ok(EmitterSummary {
                id: row.get(0)?,
                label: row.get(1)?,
                created_at_ms: row.get(2)?,
                last_seen_ms: row.get(3)?,
                observation_count: count.max(0) as u64,
                cfo_hz_mean: row.get(5)?,
                iq_gain_db_mean: row.get(6)?,
                iq_skew_rad_mean: row.get(7)?,
            })
        })?;
        let mut out = Vec::new();
        for item in rows {
            out.push(item?);
        }
        Ok(out)
    }

    pub fn list_observations_for_emitter(
        &self,
        emitter_id: i64,
        limit: usize,
    ) -> Result<Vec<ObservationRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, emitter_id, captured_at_ms, center_freq_hz, sample_rate_hz,
                    snr_db, cfo_hz, mahalanobis_dist, cosine_sim, feature_vec_blob
             FROM observations
             WHERE emitter_id = ?1
             ORDER BY captured_at_ms DESC, id DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![emitter_id, limit as i64], |row| {
            let blob: Vec<u8> = row.get(9)?;
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, f64>(3)?,
                row.get::<_, f64>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, f64>(6)?,
                row.get::<_, Option<f64>>(7)?,
                row.get::<_, Option<f64>>(8)?,
                blob,
            ))
        })?;
        let mut out = Vec::new();
        for item in rows {
            let (
                id,
                eid,
                captured_at_ms,
                center_freq_hz,
                sample_rate_hz,
                snr_db,
                cfo_hz,
                mahalanobis_dist,
                cosine_sim,
                blob,
            ) = item?;
            let feature_vec: Vec<f64> = bincode::deserialize(&blob)?;
            out.push(ObservationRecord {
                id,
                emitter_id: eid,
                captured_at_ms,
                center_freq_hz,
                sample_rate_hz,
                snr_db,
                cfo_hz,
                mahalanobis_dist,
                cosine_sim,
                feature_vec,
            });
        }
        Ok(out)
    }

    pub fn prune_or_reset(&mut self, min_observations: Option<u64>) -> Result<usize, DbError> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let deleted = match min_observations {
            None => {
                tx.execute("DELETE FROM observations", [])?;
                tx.execute("DELETE FROM emitters", [])?
            }
            Some(min_obs) => tx.execute(
                "DELETE FROM emitters WHERE observation_count < ?1",
                params![min_obs as i64],
            )?,
        };
        tx.commit()?;
        Ok(deleted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matcher::MatcherConfig;

    #[test]
    fn test_db_lifecycle_and_transactions() -> Result<(), Box<dyn std::error::Error>> {
        let mut db = SignatureDb::open_in_memory()?;
        let matcher = EmitterMatcher::new(MatcherConfig::default());
        let f1 = vec![0.25; FEATURE_DIM];
        let mut sig = matcher.new_signature(0, Some("alpha".into()), &f1, 45.0, 0.15, 0.02, 1000)?;
        let eid = db.insert_emitter(&sig)?;
        sig.emitter_id = eid;

        let mut f2 = vec![0.27; FEATURE_DIM];
        f2[0] = 0.31;
        matcher.update_signature(&mut sig, &f2, 47.0, 0.16, 0.021, 2000)?;
        let obs_id = db.record_observation_and_update(
            &sig,
            2000,
            915e6,
            2e6,
            22.5,
            47.0,
            Some(1.25),
            Some(0.99),
            &f2,
        )?;
        assert!(obs_id > 0);

        let loaded = db.load_all_emitters()?;
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].sample_count, 2);
        assert_eq!(loaded[0].label.as_deref(), Some("alpha"));

        let obs = db.list_observations_for_emitter(eid, 10)?;
        assert_eq!(obs.len(), 1);
        assert!((obs[0].snr_db - 22.5).abs() < 1e-9);

        let pruned_none = db.prune_or_reset(Some(2))?;
        assert_eq!(pruned_none, 0);
        let pruned_all = db.prune_or_reset(None)?;
        assert_eq!(pruned_all, 1);
        assert!(db.list_emitters()?.is_empty());
        Ok(())
    }
}
