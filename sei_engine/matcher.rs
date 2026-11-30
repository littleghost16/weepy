use crate::types::{EmitterSignature, FEATURE_DIM};
use nalgebra::DMatrix;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MatcherError {
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("invalid matrix length: expected {expected}, got {actual}")]
    InvalidMatrixSize { expected: usize, actual: usize },
    #[error("empty feature vector")]
    EmptyFeature,
}

#[derive(Clone, Debug)]
pub struct MatcherConfig {
    pub dim: usize,
    pub shrinkage_alpha: f64,
    pub ridge_eps: f64,
    pub mahalanobis_threshold: f64,
    pub min_cosine_sim: f64,
    pub min_update_confidence: f64,
    pub feature_scales: Vec<f64>,
}

impl Default for MatcherConfig {
    fn default() -> Self {
        let mut scales = vec![1.0; FEATURE_DIM];
        scales[25] = 0.35;
        scales[26] = 0.25;
        scales[27] = 0.5;
        scales[28] = 0.5;
        scales[29] = 0.4;
        scales[30] = 0.4;
        scales[31] = 0.4;
        Self {
            dim: FEATURE_DIM,
            shrinkage_alpha: 0.25,
            ridge_eps: 1e-4,
            mahalanobis_threshold: 7.5,
            min_cosine_sim: 0.65,
            min_update_confidence: 0.45,
            feature_scales: scales,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MatchCandidate {
    pub emitter_id: i64,
    pub label: Option<String>,
    pub mahalanobis_dist: f64,
    pub cosine_sim: f64,
    pub confidence: f64,
}

#[derive(Clone, Debug)]
pub enum MatchDecision {
    Matched(MatchCandidate),
    Unknown {
        best_candidate: Option<MatchCandidate>,
    },
}

pub struct EmitterMatcher {
    config: MatcherConfig,
    scratch_diff: Vec<f64>,
    scratch_scaled_x: Vec<f64>,
    scratch_scaled_mu: Vec<f64>,
}

impl EmitterMatcher {
    pub fn new(config: MatcherConfig) -> Self {
        let d = config.dim;
        Self {
            config,
            scratch_diff: vec![0.0; d],
            scratch_scaled_x: vec![0.0; d],
            scratch_scaled_mu: vec![0.0; d],
        }
    }

    #[inline(always)]
    pub fn config(&self) -> &MatcherConfig {
        &self.config
    }

    pub fn regularize_precision(
        cov_flat: &[f64],
        dim: usize,
        alpha: f64,
        eps: f64,
    ) -> Result<Vec<f64>, MatcherError> {
        let expected = dim * dim;
        if cov_flat.len() != expected {
            return Err(MatcherError::InvalidMatrixSize {
                expected,
                actual: cov_flat.len(),
            });
        }
        let a = alpha.clamp(0.0, 1.0);
        let one_minus_a = 1.0 - a;
        let mut reg = vec![0.0; expected];
        for i in 0..dim {
            let row = i * dim;
            for j in 0..dim {
                let c = cov_flat[row + j];
                let safe_c = if c.is_finite() { c } else { 0.0 };
                reg[row + j] = if i == j {
                    (one_minus_a * safe_c + a * safe_c.max(0.0) + eps).max(eps)
                } else {
                    one_minus_a * safe_c
                };
            }
        }
        for i in 0..dim {
            for j in (i + 1)..dim {
                let sym = 0.5 * (reg[i * dim + j] + reg[j * dim + i]);
                reg[i * dim + j] = sym;
                reg[j * dim + i] = sym;
            }
        }
        let mat = DMatrix::<f64>::from_row_slice(dim, dim, &reg);
        let inv = if let Some(chol) = mat.clone().cholesky() {
            chol.inverse()
        } else if let Some(inv_lu) = mat.clone().try_inverse() {
            inv_lu
        } else {
            let svd = mat.svd(true, true);
            svd.pseudo_inverse(eps).unwrap_or_else(|_| DMatrix::identity(dim, dim))
        };
        let mut out = vec![0.0; expected];
        for i in 0..dim {
            for j in 0..dim {
                let v = inv[(i, j)];
                out[i * dim + j] = if v.is_finite() { v } else if i == j { 1.0 / eps } else { 0.0 };
            }
        }
        Ok(out)
    }

    pub fn recover_cov_from_precision(inv_cov_flat: &[f64], dim: usize, eps: f64) -> Vec<f64> {
        let expected = dim * dim;
        if inv_cov_flat.len() != expected || dim == 0 {
            return Self::identity_flat(dim);
        }
        let mat = DMatrix::<f64>::from_row_slice(dim, dim, inv_cov_flat);
        let cov = if let Some(chol) = mat.clone().cholesky() {
            chol.inverse()
        } else if let Some(inv) = mat.try_inverse() {
            inv
        } else {
            DMatrix::identity(dim, dim) * eps.max(1e-3)
        };
        let mut out = vec![0.0; expected];
        for i in 0..dim {
            for j in 0..dim {
                let v = cov[(i, j)];
                out[i * dim + j] = if v.is_finite() { v } else if i == j { 1.0 } else { 0.0 };
            }
        }
        out
    }

    pub fn identity_flat(dim: usize) -> Vec<f64> {
        let mut m = vec![0.0; dim * dim];
        for i in 0..dim {
            m[i * dim + i] = 1.0;
        }
        m
    }

    #[inline(always)]
    fn scale_into(&self, src: &[f64], dst: &mut [f64]) {
        let n = src.len().min(dst.len());
        let scales = &self.config.feature_scales;
        for i in 0..n {
            let s = scales.get(i).copied().unwrap_or(1.0);
            let v = src[i];
            dst[i] = if v.is_finite() { v * s } else { 0.0 };
        }
    }

    pub fn mahalanobis_distance(
        x: &[f64],
        mean: &[f64],
        inv_cov: &[f64],
        scales: &[f64],
    ) -> Result<f64, MatcherError> {
        let d = x.len();
        if d == 0 {
            return Err(MatcherError::EmptyFeature);
        }
        if mean.len() != d {
            return Err(MatcherError::DimensionMismatch {
                expected: d,
                actual: mean.len(),
            });
        }
        if inv_cov.len() != d * d {
            return Err(MatcherError::InvalidMatrixSize {
                expected: d * d,
                actual: inv_cov.len(),
            });
        }
        let mut quad = 0.0_f64;
        for i in 0..d {
            let si = scales.get(i).copied().unwrap_or(1.0);
            let di = (x[i] - mean[i]) * si;
            if !di.is_finite() {
                continue;
            }
            let row = &inv_cov[i * d..(i + 1) * d];
            let mut row_dot = 0.0_f64;
            for j in 0..d {
                let sj = scales.get(j).copied().unwrap_or(1.0);
                let dj = (x[j] - mean[j]) * sj;
                row_dot += row[j] * dj;
            }
            quad += di * row_dot;
        }
        Ok(quad.max(0.0).sqrt())
    }

    #[inline]
    pub fn cosine_similarity(x: &[f64], mean: &[f64], scales: &[f64]) -> Result<f64, MatcherError> {
        let d = x.len();
        if d == 0 {
            return Err(MatcherError::EmptyFeature);
        }
        if mean.len() != d {
            return Err(MatcherError::DimensionMismatch {
                expected: d,
                actual: mean.len(),
            });
        }
        let mut dot = 0.0_f64;
        let mut nx = 0.0_f64;
        let mut nm = 0.0_f64;
        for i in 0..d {
            let s = scales.get(i).copied().unwrap_or(1.0);
            let xi = if x[i].is_finite() { x[i] * s } else { 0.0 };
            let mi = if mean[i].is_finite() { mean[i] * s } else { 0.0 };
            dot += xi * mi;
            nx += xi * xi;
            nm += mi * mi;
        }
        let denom = (nx.sqrt() * nm.sqrt()) + 1e-12;
        Ok((dot / denom).clamp(-1.0, 1.0))
    }

    pub fn score_candidate(
        &mut self,
        x: &[f64],
        emitter: &EmitterSignature,
    ) -> Result<MatchCandidate, MatcherError> {
        let d = self.config.dim;
        if x.len() != d {
            return Err(MatcherError::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }
        if emitter.feature_mean.len() != d {
            return Err(MatcherError::DimensionMismatch {
                expected: d,
                actual: emitter.feature_mean.len(),
            });
        }
        if emitter.inv_cov_matrix.len() != d * d {
            return Err(MatcherError::InvalidMatrixSize {
                expected: d * d,
                actual: emitter.inv_cov_matrix.len(),
            });
        }
        self.scale_into(x, &mut self.scratch_scaled_x);
        self.scale_into(&emitter.feature_mean, &mut self.scratch_scaled_mu);
        let mut dot = 0.0_f64;
        let mut nx = 0.0_f64;
        let mut nm = 0.0_f64;
        for i in 0..d {
            let xi = self.scratch_scaled_x[i];
            let mi = self.scratch_scaled_mu[i];
            self.scratch_diff[i] = xi - mi;
            dot += xi * mi;
            nx += xi * xi;
            nm += mi * mi;
        }
        let cosine_sim = (dot / (nx.sqrt() * nm.sqrt() + 1e-12)).clamp(-1.0, 1.0);
        let mut quad = 0.0_f64;
        for i in 0..d {
            let di = self.scratch_diff[i];
            let row = &emitter.inv_cov_matrix[i * d..(i + 1) * d];
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += row[j] * self.scratch_diff[j];
            }
            quad += di * acc;
        }
        let mahalanobis_dist = quad.max(0.0).sqrt();
        let dist_score = (-0.5 * (mahalanobis_dist / self.config.mahalanobis_threshold.max(1e-6)).powi(2)).exp();
        let cos_score = ((cosine_sim + 1.0) * 0.5).clamp(0.0, 1.0);
        let confidence = (0.75 * dist_score + 0.25 * cos_score).clamp(0.0, 1.0);
        Ok(MatchCandidate {
            emitter_id: emitter.emitter_id,
            label: emitter.label.clone(),
            mahalanobis_dist,
            cosine_sim,
            confidence,
        })
    }

    pub fn classify(
        &mut self,
        x: &[f64],
        emitters: &[EmitterSignature],
    ) -> Result<MatchDecision, MatcherError> {
        if emitters.is_empty() {
            return Ok(MatchDecision::Unknown {
                best_candidate: None,
            });
        }
        let mut best: Option<MatchCandidate> = None;
        for em in emitters {
            let cand = self.score_candidate(x, em)?;
            let replace = match &best {
                None => true,
                Some(b) => cand.mahalanobis_dist < b.mahalanobis_dist,
            };
            if replace {
                best = Some(cand);
            }
        }
        if let Some(ref b) = best {
            if b.mahalanobis_dist <= self.config.mahalanobis_threshold
                && b.cosine_sim >= self.config.min_cosine_sim
            {
                return Ok(MatchDecision::Matched(b.clone()));
            }
        }
        Ok(MatchDecision::Unknown {
            best_candidate: best,
        })
    }

    pub fn ranked_candidates(
        &mut self,
        x: &[f64],
        emitters: &[EmitterSignature],
    ) -> Result<Vec<MatchCandidate>, MatcherError> {
        let mut cands = Vec::with_capacity(emitters.len());
        for em in emitters {
            cands.push(self.score_candidate(x, em)?);
        }
        cands.sort_by(|a, b| a.mahalanobis_dist.total_cmp(&b.mahalanobis_dist));
        Ok(cands)
    }

    pub fn new_signature(
        &self,
        emitter_id: i64,
        label: Option<String>,
        feature: &[f64],
        cfo_hz: f64,
        iq_gain_db: f64,
        iq_skew_rad: f64,
        now_ms: i64,
    ) -> Result<EmitterSignature, MatcherError> {
        let d = self.config.dim;
        if feature.len() != d {
            return Err(MatcherError::DimensionMismatch {
                expected: d,
                actual: feature.len(),
            });
        }
        let clean_mean: Vec<f64> = feature
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
        let cov = Self::identity_flat(d)
            .into_iter()
            .map(|v| v * 0.25)
            .collect::<Vec<f64>>();
        let inv_cov = Self::regularize_precision(
            &cov,
            d,
            self.config.shrinkage_alpha,
            self.config.ridge_eps,
        )?;
        Ok(EmitterSignature {
            emitter_id,
            label,
            feature_mean: clean_mean,
            inv_cov_matrix: inv_cov,
            cov_matrix: cov,
            sample_count: 1,
            cfo_hz_mean: cfo_hz,
            iq_gain_db_mean: iq_gain_db,
            iq_skew_rad_mean: iq_skew_rad,
            last_seen_unix_ms: now_ms,
        })
    }

    pub fn update_signature(
        &self,
        sig: &mut EmitterSignature,
        x: &[f64],
        cfo_hz: f64,
        iq_gain_db: f64,
        iq_skew_rad: f64,
        now_ms: i64,
    ) -> Result<(), MatcherError> {
        let d = self.config.dim;
        if x.len() != d {
            return Err(MatcherError::DimensionMismatch {
                expected: d,
                actual: x.len(),
            });
        }
        if sig.feature_mean.len() != d {
            return Err(MatcherError::DimensionMismatch {
                expected: d,
                actual: sig.feature_mean.len(),
            });
        }
        if sig.cov_matrix.len() != d * d {
            sig.cov_matrix = Self::recover_cov_from_precision(&sig.inv_cov_matrix, d, self.config.ridge_eps);
        }
        let n_prev = sig.sample_count;
        let n_new = n_prev.saturating_add(1);
        let nf = n_new as f64;
        let mut stack_dp = [0.0_f64; 64];
        let mut heap_dp = Vec::new();
        let dp_slice: &mut [f64] = if d <= 64 {
            &mut stack_dp[..d]
        } else {
            heap_dp.resize(d, 0.0);
            &mut heap_dp
        };
        for i in 0..d {
            let xi = if x[i].is_finite() { x[i] } else { sig.feature_mean[i] };
            let dp = xi - sig.feature_mean[i];
            dp_slice[i] = dp;
            sig.feature_mean[i] += dp / nf;
        }
        if n_prev == 0 {
            sig.cov_matrix = Self::identity_flat(d).into_iter().map(|v| v * 0.25).collect();
        } else {
            let npf = n_prev as f64;
            let scales = &self.config.feature_scales;
            let denom = (n_new - 1).max(1) as f64;
            let m2_scale = (n_prev.saturating_sub(1)) as f64;
            let welford_factor = npf / nf;
            for i in 0..d {
                let si = scales.get(i).copied().unwrap_or(1.0);
                let dpi = dp_slice[i] * si;
                let row = i * d;
                for j in i..d {
                    let sj = scales.get(j).copied().unwrap_or(1.0);
                    let dpj = dp_slice[j] * sj;
                    let m2_prev = sig.cov_matrix[row + j] * if n_prev <= 1 { 0.0 } else { m2_scale };
                    let outer = dpi * dpj * welford_factor;
                    let updated = if n_prev == 1 {
                        (0.25 * (if i == j { 1.0 } else { 0.0 }) + outer) / denom
                    } else {
                        (m2_prev + outer) / denom
                    };
                    sig.cov_matrix[row + j] = updated;
                    sig.cov_matrix[j * d + i] = updated;
                }
            }
        }
        sig.inv_cov_matrix = Self::regularize_precision(
            &sig.cov_matrix,
            d,
            self.config.shrinkage_alpha,
            self.config.ridge_eps,
        )?;
        sig.cfo_hz_mean += (cfo_hz - sig.cfo_hz_mean) / nf;
        sig.iq_gain_db_mean += (iq_gain_db - sig.iq_gain_db_mean) / nf;
        sig.iq_skew_rad_mean += (iq_skew_rad - sig.iq_skew_rad_mean) / nf;
        sig.sample_count = n_new;
        sig.last_seen_unix_ms = now_ms;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = ((*state >> 11) as f64) / ((1u64 << 53) as f64);
        bits * 2.0 - 1.0
    }

    fn make_cluster_sample(center: &[f64], spread: f64, seed: &mut u64) -> Vec<f64> {
        center
            .iter()
            .map(|&c| c + spread * lcg_next(seed))
            .collect()
    }

    #[test]
    fn test_multi_emitter_classification_and_novelty() -> Result<(), MatcherError> {
        let mut cfg = MatcherConfig::default();
        cfg.mahalanobis_threshold = 6.0;
        cfg.min_cosine_sim = 0.70;
        let mut matcher = EmitterMatcher::new(cfg);

        let mut c1 = vec![0.1; FEATURE_DIM];
        c1[0] = 0.8;
        c1[25] = 0.4;
        let mut c2 = vec![0.1; FEATURE_DIM];
        c2[3] = 0.85;
        c2[25] = -0.6;
        let mut c3 = vec![0.05; FEATURE_DIM];
        c3[5] = 0.9;
        c3[28] = 0.75;

        let mut seed = 0x123456789abcdef0_u64;
        let s1_0 = make_cluster_sample(&c1, 0.02, &mut seed);
        let mut sig1 = matcher.new_signature(1, Some("tx_a".into()), &s1_0, 120.0, 0.2, 0.01, 1000)?;
        let s2_0 = make_cluster_sample(&c2, 0.02, &mut seed);
        let mut sig2 = matcher.new_signature(2, Some("tx_b".into()), &s2_0, -340.0, -0.3, -0.02, 1000)?;

        for step in 1..25 {
            let x1 = make_cluster_sample(&c1, 0.025, &mut seed);
            matcher.update_signature(&mut sig1, &x1, 120.0, 0.2, 0.01, 1000 + step)?;
            let x2 = make_cluster_sample(&c2, 0.025, &mut seed);
            matcher.update_signature(&mut sig2, &x2, -340.0, -0.3, -0.02, 1000 + step)?;
        }

        let emitters = vec![sig1, sig2];
        let q1 = make_cluster_sample(&c1, 0.015, &mut seed);
        match matcher.classify(&q1, &emitters)? {
            MatchDecision::Matched(m) => {
                assert_eq!(m.emitter_id, 1);
                assert!(m.mahalanobis_dist < 6.0);
                assert!(m.cosine_sim > 0.9);
            }
            MatchDecision::Unknown { .. } => panic!("expected match for emitter 1"),
        }

        let q2 = make_cluster_sample(&c2, 0.015, &mut seed);
        match matcher.classify(&q2, &emitters)? {
            MatchDecision::Matched(m) => assert_eq!(m.emitter_id, 2),
            MatchDecision::Unknown { .. } => panic!("expected match for emitter 2"),
        }

        let q3 = make_cluster_sample(&c3, 0.015, &mut seed);
        match matcher.classify(&q3, &emitters)? {
            MatchDecision::Matched(m) => panic!("unexpected match {:?}", m),
            MatchDecision::Unknown { .. } => {}
        }
        Ok(())
    }

    #[test]
    fn test_regularized_precision_on_rank_deficient_input() -> Result<(), MatcherError> {
        let d = 8;
        let mut cov = vec![0.0; d * d];
        cov[0] = 1.0;
        let inv = EmitterMatcher::regularize_precision(&cov, d, 0.2, 1e-4)?;
        assert_eq!(inv.len(), d * d);
        assert!(inv.iter().all(|v| v.is_finite()));
        let x = vec![0.2; d];
        let mu = vec![0.0; d];
        let scales = vec![1.0; d];
        let dist = EmitterMatcher::mahalanobis_distance(&x, &mu, &inv, &scales)?;
        assert!(dist.is_finite() && dist > 0.0);
        Ok(())
    }
}
