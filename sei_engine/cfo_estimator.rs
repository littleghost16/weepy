use crate::types::{CfoEstimate, Sample};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Debug)]
pub struct CfoConfig {
    pub coarse_lag: usize,
    pub fine_lag: usize,
    pub schmidl_half_len: usize,
    pub drift_slices: usize,
    pub min_samples: usize,
}

impl Default for CfoConfig {
    fn default() -> Self {
        Self {
            coarse_lag: 4,
            fine_lag: 64,
            schmidl_half_len: 32,
            drift_slices: 4,
            min_samples: 32,
        }
    }
}

pub struct CfoEstimator {
    cfg: CfoConfig,
}

impl CfoEstimator {
    pub fn new(cfg: CfoConfig) -> Self {
        Self { cfg }
    }

    #[inline(always)]
    fn lag_correlation(samples: &[Sample], lag: usize) -> (Sample, f64) {
        if lag == 0 || samples.len() <= lag {
            return (Sample::new(0.0, 0.0), 0.0);
        }
        let mut acc_re = 0.0_f64;
        let mut acc_im = 0.0_f64;
        let mut energy = 0.0_f64;
        let len = samples.len() - lag;
        for i in 0..len {
            let a = samples[i];
            let b = samples[i + lag];
            acc_re += a.re * b.re + a.im * b.im;
            acc_im += a.re * b.im - a.im * b.re;
            energy += a.norm_sqr() + b.norm_sqr();
        }
        (Sample::new(acc_re, acc_im), 0.5 * energy)
    }

    fn schmidl_cox_anchor(samples: &[Sample], half_len: usize) -> (usize, f64) {
        let m = half_len.max(8);
        if samples.len() <= 2 * m {
            return (0, 0.0);
        }
        let mut p_re = 0.0_f64;
        let mut p_im = 0.0_f64;
        let mut r = 0.0_f64;
        for k in 0..m {
            let a = samples[k];
            let b = samples[k + m];
            p_re += a.re * b.re + a.im * b.im;
            p_im += a.re * b.im - a.im * b.re;
            r += b.norm_sqr();
        }
        let mut best_d = 0usize;
        let mut best_metric = if r > 1e-18 {
            (p_re * p_re + p_im * p_im) / (r * r)
        } else {
            0.0
        };

        let limit = samples.len() - 2 * m;
        for d in 1..=limit {
            let a_out = samples[d - 1];
            let b_out = samples[d - 1 + m];
            let a_in = samples[d - 1 + m];
            let b_in = samples[d - 1 + 2 * m];

            p_re += (a_in.re * b_in.re + a_in.im * b_in.im)
                - (a_out.re * b_out.re + a_out.im * b_out.im);
            p_im += (a_in.re * b_in.im - a_in.im * b_in.re)
                - (a_out.re * b_out.im - a_out.im * b_out.re);
            r += b_in.norm_sqr() - b_out.norm_sqr();

            if r > 1e-18 {
                let metric = (p_re * p_re + p_im * p_im) / (r * r);
                if metric > best_metric {
                    best_metric = metric;
                    best_d = d;
                }
            }
        }
        (best_d, best_metric.clamp(0.0, 1.0))
    }

    pub fn estimate(&self, samples: &[Sample], fs_hz: f64, snr_db: f64) -> CfoEstimate {
        if samples.len() < self.cfg.min_samples || fs_hz <= 0.0 || !fs_hz.is_finite() {
            return CfoEstimate {
                coarse_cfo_hz: 0.0,
                fine_cfo_hz: 0.0,
                total_cfo_hz: 0.0,
                drift_hz_per_sec: 0.0,
                phase_residual_rad: 0.0,
                snr_db,
                confidence: 0.0,
            };
        }

        let half_len = self.cfg.schmidl_half_len.min(samples.len() / 4).max(8);
        let (sc_idx, sc_metric) = Self::schmidl_cox_anchor(samples, half_len);
        let max_anchor = samples.len().saturating_sub(self.cfg.min_samples);
        let steady_start = (samples.len() / 8).min(max_anchor);
        let anchor_start = if sc_metric > 0.65 && sc_idx + 2 * half_len <= samples.len() {
            sc_idx.max(steady_start).min(max_anchor)
        } else {
            steady_start
        };
        let work = &samples[anchor_start..];

        let mut coarse_lag = self.cfg.coarse_lag.max(1).min((work.len() / 4).max(1));
        let (r_c1, e_c1) = Self::lag_correlation(work, 1);
        let (r_coarse, e_coarse) = Self::lag_correlation(work, coarse_lag);
        let mut cfo_est = (fs_hz / TAU) * r_c1.arg();

        if e_coarse > 1e-18 && coarse_lag > 1 {
            let phase_c = r_coarse.arg();
            let expected_phase = TAU * cfo_est * (coarse_lag as f64) / fs_hz;
            let k = ((expected_phase - phase_c) / TAU).round();
            let unwrapped_c = phase_c + k * TAU;
            cfo_est = (fs_hz / (TAU * (coarse_lag as f64))) * unwrapped_c;
        } else {
            coarse_lag = 1;
        }
        let coarse_cfo_hz = cfo_est;

        let mut cur_lag = coarse_lag;
        let max_fine_lag = self.cfg.fine_lag.min((work.len() / 2).max(1));
        let mut fine_corr_mag = if e_c1 > 1e-18 { r_c1.norm() / e_c1 } else { 0.0 };

        while cur_lag * 2 <= max_fine_lag {
            cur_lag *= 2;
            let (r_f, e_f) = Self::lag_correlation(work, cur_lag);
            if e_f > 1e-18 && r_f.norm() / e_f > 0.08 {
                let phase_f = r_f.arg();
                let expected = TAU * cfo_est * (cur_lag as f64) / fs_hz;
                let k = ((expected - phase_f) / TAU).round();
                let unwrapped = phase_f + k * TAU;
                cfo_est = (fs_hz / (TAU * (cur_lag as f64))) * unwrapped;
                fine_corr_mag = r_f.norm() / e_f;
            }
        }

        if max_fine_lag > cur_lag && max_fine_lag < work.len() {
            let (r_f, e_f) = Self::lag_correlation(work, max_fine_lag);
            if e_f > 1e-18 && r_f.norm() / e_f > 0.08 {
                let phase_f = r_f.arg();
                let expected = TAU * cfo_est * (max_fine_lag as f64) / fs_hz;
                let k = ((expected - phase_f) / TAU).round();
                let unwrapped = phase_f + k * TAU;
                cfo_est = (fs_hz / (TAU * (max_fine_lag as f64))) * unwrapped;
                fine_corr_mag = r_f.norm() / e_f;
            }
        }

        let fine_cfo_hz = cfo_est;
        let drift_hz_per_sec = self.estimate_drift(work, fs_hz, fine_cfo_hz);

        let mut residual_var = 0.0_f64;
        let mut cnt = 0usize;
        let w_step = -TAU * fine_cfo_hz / fs_hz;
        let step_c = w_step.cos();
        let step_s = w_step.sin();
        let mut rot_re = 1.0_f64;
        let mut rot_im = 0.0_f64;
        let mut prev_re = 0.0_f64;
        let mut prev_im = 0.0_f64;
        for (idx, &z) in work.iter().enumerate() {
            let dr = z.re * rot_re - z.im * rot_im;
            let di = z.re * rot_im + z.im * rot_re;
            if idx > 0 {
                let pr = prev_re * dr + prev_im * di;
                let pi = prev_re * di - prev_im * dr;
                let dphi = pi.atan2(pr);
                residual_var += dphi * dphi;
                cnt += 1;
            }
            prev_re = dr;
            prev_im = di;
            let nr = rot_re * step_c - rot_im * step_s;
            let ni = rot_re * step_s + rot_im * step_c;
            rot_re = nr;
            rot_im = ni;
            if (idx & 255) == 255 {
                let inv_n = 1.0 / (rot_re * rot_re + rot_im * rot_im).sqrt().max(1e-15);
                rot_re *= inv_n;
                rot_im *= inv_n;
            }
        }
        let phase_residual_rad = if cnt > 0 {
            (residual_var / (cnt as f64)).sqrt().min(PI)
        } else {
            PI
        };
        let snr_weight = (1.0 / (1.0 + (-0.35 * (snr_db - 4.0)).exp())).clamp(0.0, 1.0);
        let confidence = (fine_corr_mag.clamp(0.0, 1.0) * snr_weight).clamp(0.0, 1.0);

        CfoEstimate {
            coarse_cfo_hz,
            fine_cfo_hz,
            total_cfo_hz: fine_cfo_hz,
            drift_hz_per_sec,
            phase_residual_rad,
            snr_db,
            confidence,
        }
    }

    fn estimate_drift(&self, work: &[Sample], fs_hz: f64, ref_cfo_hz: f64) -> f64 {
        let k_slices = self.cfg.drift_slices.max(2);
        let slice_len = work.len() / k_slices;
        if slice_len < 32 {
            return 0.0;
        }
        let sub_lag = (slice_len / 4).clamp(1, 32);
        let mut ts = Vec::with_capacity(k_slices);
        let mut fs = Vec::with_capacity(k_slices);

        for s in 0..k_slices {
            let start = s * slice_len;
            let end = if s + 1 == k_slices {
                work.len()
            } else {
                start + slice_len
            };
            let seg = &work[start..end];
            let (r, e) = Self::lag_correlation(seg, sub_lag);
            if e > 1e-18 && r.norm() / e > 0.1 {
                let ph = r.arg();
                let exp_ph = TAU * ref_cfo_hz * (sub_lag as f64) / fs_hz;
                let k = ((exp_ph - ph) / TAU).round();
                let f_est = (fs_hz / (TAU * (sub_lag as f64))) * (ph + k * TAU);
                let t_mid = ((start + end) as f64) * 0.5 / fs_hz;
                ts.push(t_mid);
                fs.push(f_est);
            }
        }
        if ts.len() < 2 {
            return 0.0;
        }
        let n = ts.len() as f64;
        let t_mean = ts.iter().copied().sum::<f64>() / n;
        let f_mean = fs.iter().copied().sum::<f64>() / n;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for i in 0..ts.len() {
            let dt = ts[i] - t_mean;
            num += dt * (fs[i] - f_mean);
            den += dt * dt;
        }
        if den > 1e-18 {
            num / den
        } else {
            0.0
        }
    }

    pub fn derotate_into(
        samples: &[Sample],
        cfo_hz: f64,
        fs_hz: f64,
        start_phase_rad: f64,
        out: &mut Vec<Sample>,
    ) {
        out.clear();
        out.reserve(samples.len());
        if samples.is_empty() || fs_hz <= 0.0 {
            return;
        }
        let dphi = -TAU * cfo_hz / fs_hz;
        let step_c = dphi.cos();
        let step_s = dphi.sin();
        let mut rot_re = start_phase_rad.cos();
        let mut rot_im = start_phase_rad.sin();

        for (i, &z) in samples.iter().enumerate() {
            let re = z.re * rot_re - z.im * rot_im;
            let im = z.re * rot_im + z.im * rot_re;
            out.push(Sample::new(re, im));
            let nr = rot_re * step_c - rot_im * step_s;
            let ni = rot_re * step_s + rot_im * step_c;
            rot_re = nr;
            rot_im = ni;
            if (i & 255) == 255 {
                let inv_n = 1.0 / (rot_re * rot_re + rot_im * rot_im).sqrt().max(1e-15);
                rot_re *= inv_n;
                rot_im *= inv_n;
            }
        }
    }

    pub fn derotate(samples: &[Sample], cfo_hz: f64, fs_hz: f64, start_phase_rad: f64) -> Vec<Sample> {
        let mut out = Vec::with_capacity(samples.len());
        Self::derotate_into(samples, cfo_hz, fs_hz, start_phase_rad, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cfo_beyond_fine_nyquist_and_derotation() {
        let fs_hz = 2_000_000.0;
        let true_cfo_hz = 48_320.5;
        let n_samples = 1024;
        let mut sig = Vec::with_capacity(n_samples);
        for n in 0..n_samples {
            let ph = TAU * true_cfo_hz * (n as f64) / fs_hz + 0.4;
            sig.push(Sample::new(ph.cos(), ph.sin()));
        }

        let est = CfoEstimator::new(CfoConfig::default()).estimate(&sig, fs_hz, 30.0);
        assert!(
            (est.total_cfo_hz - true_cfo_hz).abs() < 0.5,
            "cfo est {} vs {}",
            est.total_cfo_hz,
            true_cfo_hz
        );
        assert!(est.confidence > 0.9);

        let derot = CfoEstimator::derotate(&sig, est.total_cfo_hz, fs_hz, 0.0);
        let mut phase_diffs = 0.0;
        for i in 1..derot.len() {
            let p = derot[i] * derot[i - 1].conj();
            phase_diffs += p.arg().abs();
        }
        assert!(phase_diffs / ((derot.len() - 1) as f64) < 1e-4);
    }

    #[test]
    fn test_cfo_linear_drift_estimation() {
        let fs_hz = 1_000_000.0;
        let f0 = 12_000.0;
        let drift = 400_000.0;
        let n_samples = 2048;
        let mut sig = Vec::with_capacity(n_samples);
        for n in 0..n_samples {
            let t = (n as f64) / fs_hz;
            let ph = TAU * (f0 * t + 0.5 * drift * t * t);
            sig.push(Sample::new(ph.cos(), ph.sin()));
        }

        let est = CfoEstimator::new(CfoConfig::default()).estimate(&sig, fs_hz, 25.0);
        assert!(
            (est.drift_hz_per_sec - drift).abs() < 25_000.0,
            "drift {} vs {}",
            est.drift_hz_per_sec,
            drift
        );
    }
}
