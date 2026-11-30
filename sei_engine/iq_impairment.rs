use crate::types::{IqImpairment, Sample};
use nalgebra::{Matrix2, Vector2};

#[derive(Clone, Debug)]
pub struct IqImpairmentConfig {
    pub tikhonov_lambda: f64,
    pub transient_skip_frac: f64,
    pub min_samples: usize,
}

impl Default for IqImpairmentConfig {
    fn default() -> Self {
        Self {
            tikhonov_lambda: 1e-8,
            transient_skip_frac: 0.1,
            min_samples: 16,
        }
    }
}

pub struct IqImpairmentSolver {
    cfg: IqImpairmentConfig,
}

impl IqImpairmentSolver {
    pub fn new(cfg: IqImpairmentConfig) -> Self {
        Self { cfg }
    }

    #[inline]
    fn complex_mean(slice: &[Sample]) -> Sample {
        if slice.is_empty() {
            return Sample::new(0.0, 0.0);
        }
        let mut sr = 0.0_f64;
        let mut si = 0.0_f64;
        let mut cnt = 0usize;
        for &z in slice {
            if z.re.is_finite() && z.im.is_finite() {
                sr += z.re;
                si += z.im;
                cnt += 1;
            }
        }
        if cnt == 0 {
            Sample::new(0.0, 0.0)
        } else {
            let inv = 1.0 / (cnt as f64);
            Sample::new(sr * inv, si * inv)
        }
    }

    pub fn estimate_and_compensate(
        &self,
        samples: &[Sample],
        pre_noise: &[Sample],
    ) -> IqImpairment {
        let mut corrected = Vec::with_capacity(samples.len());
        let (gain_db, skew_rad, dc_i, dc_q, evm) =
            self.estimate_and_compensate_into(samples, pre_noise, &mut corrected);
        IqImpairment {
            gain_imbalance_db: gain_db,
            phase_skew_rad: skew_rad,
            dc_offset_i: dc_i,
            dc_offset_q: dc_q,
            residual_evm_rms: evm,
            corrected_samples: corrected,
        }
    }

    fn solve_params_and_matrix(
        &self,
        samples: &[Sample],
        pre_noise: &[Sample],
    ) -> (f64, f64, f64, f64, Matrix2<f64>) {
        if samples.len() < self.cfg.min_samples {
            return (0.0, 0.0, 0.0, 0.0, Matrix2::identity());
        }
        let skip = ((samples.len() as f64) * self.cfg.transient_skip_frac) as usize;
        let steady = if samples.len().saturating_sub(skip) >= self.cfg.min_samples {
            &samples[skip..]
        } else {
            samples
        };

        let sig_mean = Self::complex_mean(steady);
        let mut sig_var = 0.0_f64;
        for &z in steady {
            let dr = z.re - sig_mean.re;
            let di = z.im - sig_mean.im;
            sig_var += dr * dr + di * di;
        }
        sig_var /= steady.len() as f64;

        let dc = if pre_noise.len() >= 16 {
            let pre_mean = Self::complex_mean(pre_noise);
            if sig_var < 0.25 * sig_mean.norm_sqr() {
                pre_mean
            } else {
                Sample::new(
                    0.5 * (pre_mean.re + sig_mean.re),
                    0.5 * (pre_mean.im + sig_mean.im),
                )
            }
        } else {
            sig_mean
        };

        let mut s_ii = 0.0_f64;
        let mut s_qq = 0.0_f64;
        let mut s_iq = 0.0_f64;
        let mut cnt = 0usize;
        for &z in steady {
            if z.re.is_finite() && z.im.is_finite() {
                let i_c = z.re - dc.re;
                let q_c = z.im - dc.im;
                s_ii += i_c * i_c;
                s_qq += q_c * q_c;
                s_iq += i_c * q_c;
                cnt += 1;
            }
        }
        if cnt < self.cfg.min_samples {
            return (0.0, 0.0, dc.re, dc.im, Matrix2::identity());
        }
        let inv_n = 1.0 / (cnt as f64);
        let e_ii = s_ii * inv_n;
        let e_qq = s_qq * inv_n;
        let e_iq = s_iq * inv_n;

        let total_e = e_ii + e_qq;
        if total_e < 1e-14 {
            return (0.0, 0.0, dc.re, dc.im, Matrix2::identity());
        }

        let reg = self.cfg.tikhonov_lambda * (total_e + 1.0);
        let g00 = e_ii + reg;
        let g11 = e_qq + reg;
        let ratio_check = g00.min(g11) / g00.max(g11).max(1e-18);
        if ratio_check < 1e-8 {
            return (0.0, 0.0, dc.re, dc.im, Matrix2::identity());
        }

        let gain = (g00 / g11).sqrt().clamp(0.1, 10.0);
        let sin_theta = (e_iq / (g00 * g11).sqrt()).clamp(-0.98, 0.98);
        let cos_theta = (1.0 - sin_theta * sin_theta).max(1e-6).sqrt();

        let t_mat = Matrix2::new(gain, 0.0, sin_theta, cos_theta);
        let reg_t = t_mat.transpose() * t_mat + Matrix2::identity() * reg;
        let inv_t = if let Some(inv_direct) = t_mat.try_inverse() {
            inv_direct
        } else {
            reg_t
                .try_inverse()
                .map(|m| m * t_mat.transpose())
                .unwrap_or_else(Matrix2::identity)
        };

        let gain_db = 20.0 * gain.log10();
        let skew_rad = sin_theta.asin();
        (gain_db, skew_rad, dc.re, dc.im, inv_t)
    }

    fn compute_evm_after(
        &self,
        samples: &[Sample],
        dc_i: f64,
        dc_q: f64,
        inv_t: &Matrix2<f64>,
    ) -> f64 {
        let skip = ((samples.len() as f64) * self.cfg.transient_skip_frac) as usize;
        let steady = if samples.len().saturating_sub(skip) >= self.cfg.min_samples {
            &samples[skip..]
        } else {
            samples
        };
        if steady.is_empty() {
            return 0.0;
        }
        let m00 = inv_t[(0, 0)];
        let m01 = inv_t[(0, 1)];
        let m10 = inv_t[(1, 0)];
        let m11 = inv_t[(1, 1)];

        let mut sum_r = 0.0_f64;
        let mut sum_r2 = 0.0_f64;
        let mut cnt = 0usize;
        for &z in steady {
            let ci = z.re - dc_i;
            let cq = z.im - dc_q;
            let si = m00 * ci + m01 * cq;
            let sq = m10 * ci + m11 * cq;
            let r2 = si * si + sq * sq;
            if r2.is_finite() {
                sum_r += r2.sqrt();
                sum_r2 += r2;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return 0.0;
        }
        let inv_n = 1.0 / (cnt as f64);
        let mean_r = sum_r * inv_n;
        let mean_r2 = sum_r2 * inv_n;
        let var_r = (mean_r2 - mean_r * mean_r).max(0.0);
        let rms = mean_r2.sqrt().max(1e-12);
        (var_r.sqrt() / rms).clamp(0.0, 2.0)
    }

    pub fn estimate_and_compensate_into(
        &self,
        samples: &[Sample],
        pre_noise: &[Sample],
        out: &mut Vec<Sample>,
    ) -> (f64, f64, f64, f64, f64) {
        out.clear();
        out.reserve(samples.len());
        let (gain_db, skew_rad, dc_i, dc_q, inv_t) =
            self.solve_params_and_matrix(samples, pre_noise);
        let m00 = inv_t[(0, 0)];
        let m01 = inv_t[(0, 1)];
        let m10 = inv_t[(1, 0)];
        let m11 = inv_t[(1, 1)];

        for &z in samples {
            let v = Vector2::new(z.re - dc_i, z.im - dc_q);
            let si = m00 * v.x + m01 * v.y;
            let sq = m10 * v.x + m11 * v.y;
            out.push(Sample::new(si, sq));
        }
        let evm = self.compute_evm_after(samples, dc_i, dc_q, &inv_t);
        (gain_db, skew_rad, dc_i, dc_q, evm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn test_iq_impairment_recovery_and_compensation() {
        let n = 1024;
        let true_dc_i = 0.08;
        let true_dc_q = -0.05;
        let true_gain = 1.18;
        let true_gain_db = 20.0 * true_gain.log10();
        let true_skew = 0.14_f64;

        let mut pre_noise = Vec::with_capacity(128);
        for k in 0..128 {
            let n_i = 0.002 * ((k as f64) * 1.7).sin();
            let n_q = 0.002 * ((k as f64) * 2.3).cos();
            pre_noise.push(Sample::new(true_dc_i + n_i, true_dc_q + n_q));
        }

        let mut impaired = Vec::with_capacity(n);
        for k in 0..n {
            let ph = TAU * 13.0 * (k as f64) / (n as f64) + 0.35;
            let s_i = ph.cos();
            let s_q = ph.sin();
            let y_i = true_dc_i + true_gain * s_i;
            let y_q = true_dc_q + true_skew.sin() * s_i + true_skew.cos() * s_q;
            impaired.push(Sample::new(y_i, y_q));
        }

        let solver = IqImpairmentSolver::new(IqImpairmentConfig::default());
        let res = solver.estimate_and_compensate(&impaired, &pre_noise);

        assert!((res.dc_offset_i - true_dc_i).abs() < 0.01);
        assert!((res.dc_offset_q - true_dc_q).abs() < 0.01);
        assert!(
            (res.gain_imbalance_db - true_gain_db).abs() < 0.15,
            "gain {} vs {}",
            res.gain_imbalance_db,
            true_gain_db
        );
        assert!(
            (res.phase_skew_rad - true_skew).abs() < 0.02,
            "skew {} vs {}",
            res.phase_skew_rad,
            true_skew
        );
        assert!(res.residual_evm_rms < 0.02, "evm {}", res.residual_evm_rms);
    }

    #[test]
    fn test_iq_rank_deficient_and_empty_safety() {
        let solver = IqImpairmentSolver::new(IqImpairmentConfig::default());
        let empty = solver.estimate_and_compensate(&[], &[]);
        assert!(empty.corrected_samples.is_empty());
        assert_eq!(empty.gain_imbalance_db, 0.0);

        let constant = vec![Sample::new(0.5, 0.5); 64];
        let res = solver.estimate_and_compensate(&constant, &[]);
        assert!(res.gain_imbalance_db.is_finite());
        assert!(res.phase_skew_rad.is_finite());
        assert_eq!(res.corrected_samples.len(), 64);
    }
}
