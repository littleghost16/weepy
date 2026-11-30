use crate::transient_extractor::{TransientExtractor, TransientTrajectory};
use crate::types::{CfoEstimate, IqImpairment, TransientFeatures, FEATURE_DIM};
use num_complex::Complex;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct EmdConfig {
    pub max_imfs: usize,
    pub max_sift_iters: usize,
    pub cauchy_sd_thresh: f64,
    pub pad_extrema: usize,
}

impl Default for EmdConfig {
    fn default() -> Self {
        Self {
            max_imfs: 6,
            max_sift_iters: 36,
            cauchy_sd_thresh: 0.04,
            pad_extrema: 2,
        }
    }
}

pub struct EmdWorkspace {
    cfg: EmdConfig,
    residue: Vec<f64>,
    h: Vec<f64>,
    prev_h: Vec<f64>,
    upper_env: Vec<f64>,
    lower_env: Vec<f64>,
    max_idx: Vec<usize>,
    min_idx: Vec<usize>,
    knots_x: Vec<f64>,
    knots_y: Vec<f64>,
    sp_h: Vec<f64>,
    sp_alpha: Vec<f64>,
    sp_l: Vec<f64>,
    sp_mu: Vec<f64>,
    sp_z: Vec<f64>,
    sp_c: Vec<f64>,
    sp_b: Vec<f64>,
    sp_d: Vec<f64>,
    analytic_scratch: Vec<Complex<f64>>,
    phase_scratch: Vec<f64>,
}

impl EmdWorkspace {
    pub fn new(cfg: EmdConfig) -> Self {
        Self {
            cfg,
            residue: Vec::new(),
            h: Vec::new(),
            prev_h: Vec::new(),
            upper_env: Vec::new(),
            lower_env: Vec::new(),
            max_idx: Vec::new(),
            min_idx: Vec::new(),
            knots_x: Vec::new(),
            knots_y: Vec::new(),
            sp_h: Vec::new(),
            sp_alpha: Vec::new(),
            sp_l: Vec::new(),
            sp_mu: Vec::new(),
            sp_z: Vec::new(),
            sp_c: Vec::new(),
            sp_b: Vec::new(),
            sp_d: Vec::new(),
            analytic_scratch: Vec::new(),
            phase_scratch: Vec::new(),
        }
    }

    fn find_extrema(sig: &[f64], maxima: &mut Vec<usize>, minima: &mut Vec<usize>) -> usize {
        maxima.clear();
        minima.clear();
        let n = sig.len();
        if n < 3 {
            return 0;
        }
        let mut i = 1usize;
        while i + 1 < n {
            let v = sig[i];
            let mut j = i;
            while j + 1 < n && (sig[j + 1] - v).abs() <= 1e-15 {
                j += 1;
            }
            if j + 1 < n {
                let left = sig[i - 1];
                let right = sig[j + 1];
                let mid = (i + j) / 2;
                if v > left && v > right {
                    maxima.push(mid);
                } else if v < left && v < right {
                    minima.push(mid);
                }
            }
            i = j + 1;
        }

        let mut zc = 0usize;
        let mut prev_sign = 0i8;
        for &v in sig {
            let s = if v > 1e-15 {
                1
            } else if v < -1e-15 {
                -1
            } else {
                0
            };
            if s != 0 {
                if prev_sign != 0 && s != prev_sign {
                    zc += 1;
                }
                prev_sign = s;
            }
        }
        zc
    }

    fn build_padded_knots(&mut self, sig: &[f64], extrema: &[usize], is_max: bool) {
        self.knots_x.clear();
        self.knots_y.clear();
        let n = sig.len();
        let last_x = (n - 1) as f64;
        let p = self.cfg.pad_extrema.min(extrema.len());

        for k in (0..p).rev() {
            let idx = extrema[k];
            if idx > 0 {
                self.knots_x.push(-(idx as f64));
                self.knots_y.push(sig[idx]);
            }
        }

        let first_ext_y = sig[extrema[0]];
        let left_y = if is_max {
            sig[0].max(first_ext_y)
        } else {
            sig[0].min(first_ext_y)
        };
        if self.knots_x.is_empty() || self.knots_x[0] > 0.0 {
            if self.knots_x.is_empty() {
                self.knots_x.push(0.0);
                self.knots_y.push(left_y);
            } else if extrema[0] != 0 {
                self.knots_x.push(0.0);
                self.knots_y.push(left_y);
            }
        }

        for &idx in extrema {
            let x = idx as f64;
            if self
                .knots_x
                .last()
                .map(|&lx| x > lx + 1e-9)
                .unwrap_or(true)
            {
                self.knots_x.push(x);
                self.knots_y.push(sig[idx]);
            }
        }

        let last_ext_idx = extrema[extrema.len() - 1];
        let last_ext_y = sig[last_ext_idx];
        let right_y = if is_max {
            sig[n - 1].max(last_ext_y)
        } else {
            sig[n - 1].min(last_ext_y)
        };
        if last_ext_idx != n - 1 {
            self.knots_x.push(last_x);
            self.knots_y.push(right_y);
        }

        for k in 0..p {
            let idx = extrema[extrema.len() - 1 - k];
            if idx < n - 1 {
                let rx = 2.0 * last_x - (idx as f64);
                if self.knots_x.last().map(|&lx| rx > lx + 1e-9).unwrap_or(true) {
                    self.knots_x.push(rx);
                    self.knots_y.push(sig[idx]);
                }
            }
        }
    }

    fn eval_cubic_spline_envelope(&mut self, n: usize, out_upper: bool) {
        let m = self.knots_x.len();
        let out = if out_upper {
            &mut self.upper_env
        } else {
            &mut self.lower_env
        };
        out.clear();
        out.resize(n, 0.0);

        if m == 0 {
            return;
        }
        if m == 1 {
            out.fill(self.knots_y[0]);
            return;
        }
        if m == 2 {
            let x0 = self.knots_x[0];
            let y0 = self.knots_y[0];
            let dx = (self.knots_x[1] - x0).max(1e-12);
            let slope = (self.knots_y[1] - y0) / dx;
            for i in 0..n {
                out[i] = y0 + slope * ((i as f64) - x0);
            }
            return;
        }

        let segs = m - 1;
        self.sp_h.clear();
        for i in 0..segs {
            self.sp_h.push((self.knots_x[i + 1] - self.knots_x[i]).max(1e-9));
        }

        self.sp_alpha.clear();
        self.sp_alpha.resize(m, 0.0);
        for i in 1..segs {
            let t1 = (3.0 / self.sp_h[i]) * (self.knots_y[i + 1] - self.knots_y[i]);
            let t0 = (3.0 / self.sp_h[i - 1]) * (self.knots_y[i] - self.knots_y[i - 1]);
            self.sp_alpha[i] = t1 - t0;
        }

        self.sp_l.clear();
        self.sp_mu.clear();
        self.sp_z.clear();
        self.sp_l.resize(m, 1.0);
        self.sp_mu.resize(m, 0.0);
        self.sp_z.resize(m, 0.0);

        for i in 1..segs {
            let l_i = 2.0 * (self.knots_x[i + 1] - self.knots_x[i - 1])
                - self.sp_h[i - 1] * self.sp_mu[i - 1];
            let safe_l = if l_i.abs() < 1e-12 { 1e-12 } else { l_i };
            self.sp_l[i] = safe_l;
            self.sp_mu[i] = self.sp_h[i] / safe_l;
            self.sp_z[i] = (self.sp_alpha[i] - self.sp_h[i - 1] * self.sp_z[i - 1]) / safe_l;
        }

        self.sp_c.clear();
        self.sp_b.clear();
        self.sp_d.clear();
        self.sp_c.resize(m, 0.0);
        self.sp_b.resize(segs, 0.0);
        self.sp_d.resize(segs, 0.0);

        for j in (0..segs).rev() {
            self.sp_c[j] = self.sp_z[j] - self.sp_mu[j] * self.sp_c[j + 1];
            let hj = self.sp_h[j];
            self.sp_b[j] = (self.knots_y[j + 1] - self.knots_y[j]) / hj
                - hj * (self.sp_c[j + 1] + 2.0 * self.sp_c[j]) / 3.0;
            self.sp_d[j] = (self.sp_c[j + 1] - self.sp_c[j]) / (3.0 * hj);
        }

        let mut knot = 0usize;
        for i in 0..n {
            let x = i as f64;
            while knot + 1 < segs && x > self.knots_x[knot + 1] {
                knot += 1;
            }
            let dx = x - self.knots_x[knot];
            let y = self.knots_y[knot]
                + self.sp_b[knot] * dx
                + self.sp_c[knot] * dx * dx
                + self.sp_d[knot] * dx * dx * dx;
            out[i] = if y.is_finite() { y } else { self.knots_y[knot] };
        }
    }

    pub fn decompose(&mut self, signal: &[f64]) -> (Vec<Vec<f64>>, Vec<f64>) {
        let n = signal.len();
        if n < 6 {
            return (Vec::new(), signal.to_vec());
        }
        self.residue.clear();
        self.residue.extend(
            signal
                .iter()
                .map(|&v| if v.is_finite() { v } else { 0.0 }),
        );
        self.h.resize(n, 0.0);
        self.prev_h.resize(n, 0.0);

        let mut imfs = Vec::with_capacity(self.cfg.max_imfs);
        for _ in 0..self.cfg.max_imfs {
            self.h.copy_from_slice(&self.residue);
            let mut extracted = false;

            for iter in 0..self.cfg.max_sift_iters {
                let zc = Self::find_extrema(&self.h, &mut self.max_idx, &mut self.min_idx);
                if self.max_idx.len() < 2 || self.min_idx.len() < 2 {
                    break;
                }
                extracted = true;
                self.prev_h.copy_from_slice(&self.h);

                let max_pts = std::mem::take(&mut self.max_idx);
                self.build_padded_knots(&self.h, &max_pts, true);
                self.max_idx = max_pts;
                self.eval_cubic_spline_envelope(n, true);

                let min_pts = std::mem::take(&mut self.min_idx);
                self.build_padded_knots(&self.h, &min_pts, false);
                self.min_idx = min_pts;
                self.eval_cubic_spline_envelope(n, false);

                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for k in 0..n {
                    let m = 0.5 * (self.upper_env[k] + self.lower_env[k]);
                    let prev = self.prev_h[k];
                    let next = prev - m;
                    self.h[k] = next;
                    let diff = next - prev;
                    num += diff * diff;
                    den += prev * prev;
                }
                let sd = num / (den + 1e-15);
                let n_ext = self.max_idx.len() + self.min_idx.len();
                let imf_ok = (n_ext as isize - zc as isize).abs() <= 1;
                if iter >= 2 && sd < self.cfg.cauchy_sd_thresh && imf_ok {
                    break;
                }
            }

            if !extracted {
                break;
            }
            let h_energy: f64 = self.h.iter().map(|&v| v * v).sum();
            if h_energy < 1e-18 {
                break;
            }
            imfs.push(self.h.clone());
            for k in 0..n {
                self.residue[k] -= self.h[k];
            }
        }

        (imfs, self.residue.clone())
    }

    pub fn build_transient_features(
        &mut self,
        transient_ext: &mut TransientExtractor,
        traj: &TransientTrajectory,
        cfo: &CfoEstimate,
        iq: &IqImpairment,
        fs_hz: f64,
    ) -> TransientFeatures {
        let n = traj.inst_amp.len();
        let mut composite = Vec::with_capacity(n);
        if n >= 8 {
            let amp_mean = traj.inst_amp.iter().copied().sum::<f64>() / (n as f64);
            let amp_scale = amp_mean.max(1e-9);
            let f_mean = traj.inst_freq_hz.iter().copied().sum::<f64>() / (n as f64);
            let f_scale = (fs_hz * 0.05).max(1.0);
            let steady_start = (n * 2 / 3).min(n.saturating_sub(2));
            let s_len = n - steady_start;
            let mut ph_slope = 0.0_f64;
            let mut ph_intercept = traj.inst_phase_unwrapped[steady_start];
            if s_len >= 2 {
                let t_mean = 0.5 * ((steady_start + n - 1) as f64);
                let p_mean = traj.inst_phase_unwrapped[steady_start..]
                    .iter()
                    .copied()
                    .sum::<f64>()
                    / (s_len as f64);
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for k in steady_start..n {
                    let dt = (k as f64) - t_mean;
                    num += dt * (traj.inst_phase_unwrapped[k] - p_mean);
                    den += dt * dt;
                }
                if den > 1e-18 {
                    ph_slope = num / den;
                }
                ph_intercept = p_mean - ph_slope * t_mean;
            }
            for k in 0..n {
                let a_term = (traj.inst_amp[k] - amp_mean) / amp_scale;
                let f_term = (traj.inst_freq_hz[k] - f_mean) / f_scale;
                let p_term =
                    ((traj.inst_phase_unwrapped[k] - (ph_intercept + ph_slope * (k as f64))) / PI)
                        .clamp(-2.0, 2.0);
                composite.push(0.50 * a_term + 0.30 * f_term + 0.20 * p_term);
            }
        }

        let total_energy = composite.iter().map(|&v| v * v).sum::<f64>() + 1e-15;
        let (imfs, residue) = self.decompose(&composite);

        let mut emd_imf_energies = vec![0.0_f64; self.cfg.max_imfs + 1];
        let mut emd_inst_freq_stats = vec![0.0_f64; self.cfg.max_imfs * 3];
        let nyq = (fs_hz * 0.5).max(1.0);

        for idx in 0..self.cfg.max_imfs {
            if idx < imfs.len() {
                let imf = &imfs[idx];
                let e: f64 = imf.iter().map(|&v| v * v).sum();
                emd_imf_energies[idx] = (e / total_energy).clamp(0.0, 1.0);

                transient_ext.hilbert_analytic_real_into(imf, 12, &mut self.analytic_scratch);
                self.phase_scratch.clear();
                let mut amp_peak = 0.0_f64;
                for z in &self.analytic_scratch {
                    let a = z.norm();
                    if a > amp_peak {
                        amp_peak = a;
                    }
                    self.phase_scratch.push(z.im.atan2(z.re));
                }
                let unwrapped = TransientExtractor::unwrap_phase(&self.phase_scratch);
                let inst_f = TransientExtractor::inst_freq_smoothed(&unwrapped, fs_hz);
                if !inst_f.is_empty() {
                    let mut sum_f = 0.0_f64;
                    let mut sum_f2 = 0.0_f64;
                    let mut cnt = 0usize;
                    for &fv in &inst_f {
                        let fn_abs = (fv.abs() / nyq).clamp(0.0, 1.0);
                        sum_f += fn_abs;
                        sum_f2 += fn_abs * fn_abs;
                        cnt += 1;
                    }
                    let inv_c = 1.0 / (cnt.max(1) as f64);
                    let f_mean = sum_f * inv_c;
                    let f_std = (sum_f2 * inv_c - f_mean * f_mean).max(0.0).sqrt();
                    emd_inst_freq_stats[idx * 3] = f_mean;
                    emd_inst_freq_stats[idx * 3 + 1] = f_std;
                    emd_inst_freq_stats[idx * 3 + 2] = (amp_peak * 0.5).clamp(0.0, 2.0);
                }
            }
        }
        let res_e: f64 = residue.iter().map(|&v| v * v).sum();
        emd_imf_energies[self.cfg.max_imfs] = (res_e / total_energy).clamp(0.0, 1.0);

        let mut embedding = vec![0.0_f64; FEATURE_DIM];
        for i in 0..7.min(emd_imf_energies.len()) {
            embedding[i] = emd_imf_energies[i];
        }
        for i in 0..18.min(emd_inst_freq_stats.len()) {
            embedding[7 + i] = emd_inst_freq_stats[i];
        }
        embedding[25] = (cfo.total_cfo_hz / (fs_hz * 0.05).max(1.0)).clamp(-2.0, 2.0);
        embedding[26] = (cfo.drift_hz_per_sec / (fs_hz * 0.1).max(1.0)).clamp(-2.0, 2.0);
        embedding[27] = (iq.gain_imbalance_db / 3.0).clamp(-2.0, 2.0);
        embedding[28] = (iq.phase_skew_rad / 0.25).clamp(-2.0, 2.0);
        embedding[29] = (iq.residual_evm_rms * 5.0).clamp(0.0, 2.0);
        embedding[30] = (traj.rise_time_samples / (n.max(1) as f64)).clamp(0.0, 2.0);
        embedding[31] = traj.overshoot_ratio.clamp(0.0, 2.0);

        for v in &mut embedding {
            if !v.is_finite() {
                *v = 0.0;
            }
        }

        TransientFeatures {
            inst_amp: traj.inst_amp.clone(),
            inst_phase_unwrapped: traj.inst_phase_unwrapped.clone(),
            inst_freq_hz: traj.inst_freq_hz.clone(),
            turn_on_sample_idx: traj.turn_on_sample_idx,
            settling_samples: traj.settling_samples,
            rise_time_samples: traj.rise_time_samples,
            overshoot_ratio: traj.overshoot_ratio,
            peak_freq_excursion_hz: traj.peak_freq_excursion_hz,
            integrated_phase_error_rad: traj.integrated_phase_error_rad,
            emd_imf_energies,
            emd_inst_freq_stats,
            embedding,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transient_extractor::TransientConfig;
    use crate::types::Sample;
    use std::f64::consts::TAU;

    #[test]
    fn test_emd_two_tone_separation_and_embedding_dim() {
        let n = 192;
        let sig: Vec<f64> = (0..n)
            .map(|k| {
                let t = k as f64;
                1.2 * (TAU * 0.18 * t).sin() + 0.7 * (TAU * 0.03 * t).cos() + 0.005 * t
            })
            .collect();

        let mut emd = EmdWorkspace::new(EmdConfig::default());
        let (imfs, res) = emd.decompose(&sig);
        assert!(imfs.len() >= 2, "expected >=2 IMFs, got {}", imfs.len());
        assert_eq!(res.len(), n);

        let mut recon = res.clone();
        for imf in &imfs {
            for k in 0..n {
                recon[k] += imf[k];
            }
        }
        for k in 0..n {
            assert!((recon[k] - sig[k]).abs() < 1e-9);
        }
    }

    #[test]
    fn test_flat_signal_fallback_and_full_feature_vector() {
        let mut emd = EmdWorkspace::new(EmdConfig::default());
        let (imfs, res) = emd.decompose(&vec![1.0; 32]);
        assert!(imfs.is_empty());
        assert_eq!(res.len(), 32);

        let mut ext = TransientExtractor::new(TransientConfig::default());
        let samples: Vec<Sample> = (0..192)
            .map(|k| {
                let env = 1.0 - (-(k as f64) / 12.0).exp();
                let ph = 0.08 * (k as f64);
                Sample::new(env * ph.cos(), env * ph.sin())
            })
            .collect();
        let traj = ext.extract_transient(&samples, 100, 2_000_000.0);
        let cfo = CfoEstimate {
            coarse_cfo_hz: 1500.0,
            fine_cfo_hz: 1502.3,
            total_cfo_hz: 1502.3,
            drift_hz_per_sec: 120.0,
            phase_residual_rad: 0.01,
            snr_db: 24.0,
            confidence: 0.95,
        };
        let iq = IqImpairment {
            gain_imbalance_db: 0.25,
            phase_skew_rad: 0.03,
            dc_offset_i: 0.01,
            dc_offset_q: -0.01,
            residual_evm_rms: 0.02,
            corrected_samples: Vec::new(),
        };
        let feat = emd.build_transient_features(&mut ext, &traj, &cfo, &iq, 2_000_000.0);
        assert_eq!(feat.embedding.len(), FEATURE_DIM);
        assert!(feat.embedding.iter().all(|v| v.is_finite()));
    }
}
