use crate::types::Sample;
use num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct TransientConfig {
    pub transient_len: usize,
    pub pad_len: usize,
    pub smooth_diff_half_win: usize,
}

impl Default for TransientConfig {
    fn default() -> Self {
        Self {
            transient_len: 192,
            pad_len: 32,
            smooth_diff_half_win: 2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TransientTrajectory {
    pub inst_amp: Vec<f64>,
    pub inst_phase_unwrapped: Vec<f64>,
    pub inst_freq_hz: Vec<f64>,
    pub turn_on_sample_idx: usize,
    pub settling_samples: usize,
    pub rise_time_samples: f64,
    pub overshoot_ratio: f64,
    pub peak_freq_excursion_hz: f64,
    pub integrated_phase_error_rad: f64,
}

struct FftPlanPair {
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    scratch: Vec<Complex<f64>>,
}

pub struct TransientExtractor {
    cfg: TransientConfig,
    planner: FftPlanner<f64>,
    plans: HashMap<usize, FftPlanPair>,
    fft_buf: Vec<Complex<f64>>,
    padded_scratch: Vec<f64>,
    padded_i: Vec<f64>,
    padded_q: Vec<f64>,
    analytic_i: Vec<Complex<f64>>,
    analytic_q: Vec<Complex<f64>>,
}

impl TransientExtractor {
    pub fn new(cfg: TransientConfig) -> Self {
        Self {
            cfg,
            planner: FftPlanner::new(),
            plans: HashMap::new(),
            fft_buf: Vec::new(),
            padded_scratch: Vec::new(),
            padded_i: Vec::new(),
            padded_q: Vec::new(),
            analytic_i: Vec::new(),
            analytic_q: Vec::new(),
        }
    }

    fn ensure_plan(&mut self, n_fft: usize) -> &mut FftPlanPair {
        let planner = &mut self.planner;
        self.plans.entry(n_fft).or_insert_with(|| {
            let fwd = planner.plan_fft_forward(n_fft);
            let inv = planner.plan_fft_inverse(n_fft);
            let scratch_len = fwd
                .get_inplace_scratch_len()
                .max(inv.get_inplace_scratch_len());
            FftPlanPair {
                fwd,
                inv,
                scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            }
        })
    }

    fn fill_mirror_padded(src: &[f64], pad: usize, dst: &mut Vec<f64>) -> usize {
        let len = src.len();
        let eff_pad = pad.min(len.saturating_sub(1));
        let total = len + 2 * eff_pad;
        let n_fft = total.next_power_of_two().max(8);
        dst.clear();
        dst.reserve(n_fft);

        for k in (1..=eff_pad).rev() {
            dst.push(src[k]);
        }
        dst.extend_from_slice(src);
        for k in 1..=eff_pad {
            let idx = len.saturating_sub(1 + k);
            dst.push(src[idx]);
        }
        let tail_val = src[len - 1];
        while dst.len() < n_fft {
            dst.push(tail_val);
        }
        eff_pad
    }

    pub fn hilbert_analytic_real_into(
        &mut self,
        signal: &[f64],
        pad_len: usize,
        out: &mut Vec<Complex<f64>>,
    ) {
        out.clear();
        if signal.is_empty() {
            return;
        }
        if signal.len() == 1 {
            out.push(Complex::new(signal[0], 0.0));
            return;
        }
        let mut padded = std::mem::take(&mut self.padded_scratch);
        let eff_pad = Self::fill_mirror_padded(signal, pad_len, &mut padded);
        let n_fft = padded.len();

        self.fft_buf.clear();
        self.fft_buf.reserve(n_fft);
        for &v in &padded {
            self.fft_buf.push(Complex::new(if v.is_finite() { v } else { 0.0 }, 0.0));
        }
        self.padded_scratch = padded;

        let plan = self.ensure_plan(n_fft);
        plan.fwd
            .process_with_scratch(&mut self.fft_buf, &mut plan.scratch);

        let half = n_fft / 2;
        for k in 1..half {
            self.fft_buf[k] *= 2.0;
        }
        for k in (half + 1)..n_fft {
            self.fft_buf[k] = Complex::new(0.0, 0.0);
        }

        plan.inv
            .process_with_scratch(&mut self.fft_buf, &mut plan.scratch);

        let inv_n = 1.0 / (n_fft as f64);
        out.reserve(signal.len());
        for k in eff_pad..(eff_pad + signal.len()) {
            out.push(self.fft_buf[k] * inv_n);
        }
    }

    pub fn hilbert_analytic_real(&mut self, signal: &[f64]) -> Vec<Complex<f64>> {
        let mut out = Vec::with_capacity(signal.len());
        self.hilbert_analytic_real_into(signal, self.cfg.pad_len, &mut out);
        out
    }

    pub fn unwrap_phase(phases: &[f64]) -> Vec<f64> {
        if phases.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(phases.len());
        let mut offset = 0.0_f64;
        let mut prev = phases[0];
        out.push(prev);
        for &cur in &phases[1..] {
            let mut diff = cur - prev;
            if diff > PI {
                offset -= TAU * ((diff + PI) / TAU).floor();
            } else if diff < -PI {
                offset += TAU * ((-diff + PI) / TAU).floor();
            }
            diff = cur + offset;
            let last = *out.last().unwrap_or(&0.0);
            if diff - last > PI {
                offset -= TAU;
                diff = cur + offset;
            } else if diff - last < -PI {
                offset += TAU;
                diff = cur + offset;
            }
            out.push(diff);
            prev = cur;
        }
        out
    }

    pub fn inst_freq_smoothed_win(
        unwrapped_phase: &[f64],
        fs_hz: f64,
        half_win: usize,
    ) -> Vec<f64> {
        let n = unwrapped_phase.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![0.0];
        }
        let scale = fs_hz / TAU;
        let h = half_win.clamp(1, 8);
        let mut freq = vec![0.0_f64; n];
        freq[0] = (unwrapped_phase[1] - unwrapped_phase[0]) * scale;
        freq[n - 1] = (unwrapped_phase[n - 1] - unwrapped_phase[n - 2]) * scale;
        let norm = ((h * (h + 1) * (2 * h + 1)) as f64) / 3.0;
        for i in 1..(n - 1) {
            if i >= h && i + h < n {
                let mut acc = 0.0_f64;
                for m in 1..=h {
                    acc += (m as f64) * (unwrapped_phase[i + m] - unwrapped_phase[i - m]);
                }
                freq[i] = (acc / norm) * scale;
            } else {
                freq[i] = 0.5 * (unwrapped_phase[i + 1] - unwrapped_phase[i - 1]) * scale;
            }
        }
        freq
    }

    pub fn inst_freq_smoothed(unwrapped_phase: &[f64], fs_hz: f64) -> Vec<f64> {
        Self::inst_freq_smoothed_win(unwrapped_phase, fs_hz, 2)
    }

    pub fn extract_transient(
        &mut self,
        samples: &[Sample],
        turn_on_sample_idx: usize,
        fs_hz: f64,
    ) -> TransientTrajectory {
        let win_len = samples.len().min(self.cfg.transient_len).max(1);
        if samples.is_empty() || fs_hz <= 0.0 {
            return TransientTrajectory {
                inst_amp: Vec::new(),
                inst_phase_unwrapped: Vec::new(),
                inst_freq_hz: Vec::new(),
                turn_on_sample_idx,
                settling_samples: 0,
                rise_time_samples: 0.0,
                overshoot_ratio: 0.0,
                peak_freq_excursion_hz: 0.0,
                integrated_phase_error_rad: 0.0,
            };
        }

        let win = &samples[..win_len];
        self.padded_i.clear();
        self.padded_q.clear();
        self.padded_i.reserve(win_len);
        self.padded_q.reserve(win_len);
        for &z in win {
            self.padded_i.push(z.re);
            self.padded_q.push(z.im);
        }

        let sig_i = std::mem::take(&mut self.padded_i);
        let sig_q = std::mem::take(&mut self.padded_q);
        let mut an_i = std::mem::take(&mut self.analytic_i);
        let mut an_q = std::mem::take(&mut self.analytic_q);
        self.hilbert_analytic_real_into(&sig_i, self.cfg.pad_len, &mut an_i);
        self.hilbert_analytic_real_into(&sig_q, self.cfg.pad_len, &mut an_q);
        self.padded_i = sig_i;
        self.padded_q = sig_q;

        let mut inst_amp = Vec::with_capacity(win_len);
        let mut raw_phase = Vec::with_capacity(win_len);
        for k in 0..win_len {
            let env_sq = 0.5 * (an_i[k].norm_sqr() + an_q[k].norm_sqr());
            let base_sq = win[k].norm_sqr();
            let amp = (0.5 * env_sq.sqrt() + 0.5 * base_sq.sqrt()).max(0.0);
            inst_amp.push(amp);
            raw_phase.push(win[k].im.atan2(win[k].re));
        }
        self.analytic_i = an_i;
        self.analytic_q = an_q;

        let inst_phase_unwrapped = Self::unwrap_phase(&raw_phase);
        let inst_freq_hz = Self::inst_freq_smoothed_win(
            &inst_phase_unwrapped,
            fs_hz,
            self.cfg.smooth_diff_half_win,
        );

        let steady_start = (win_len * 2 / 3).min(win_len.saturating_sub(1));
        let steady_slice = &inst_amp[steady_start..];
        let steady_amp = (steady_slice.iter().copied().sum::<f64>()
            / (steady_slice.len().max(1) as f64))
            .max(1e-12);

        let peak_amp = inst_amp.iter().copied().fold(0.0_f64, f64::max);
        let overshoot_ratio = ((peak_amp - steady_amp) / steady_amp).max(0.0);

        let lo_level = 0.1 * steady_amp;
        let hi_level = 0.9 * steady_amp;
        let mut t_10: Option<f64> = None;
        let mut t_90: Option<f64> = None;
        for (idx, &a) in inst_amp.iter().enumerate() {
            if t_10.is_none() && a >= lo_level {
                if idx > 0 {
                    let prev = inst_amp[idx - 1];
                    let frac = ((lo_level - prev) / (a - prev).max(1e-12)).clamp(0.0, 1.0);
                    t_10 = Some((idx - 1) as f64 + frac);
                } else {
                    t_10 = Some(0.0);
                }
            }
            if t_90.is_none() && a >= hi_level {
                if idx > 0 {
                    let prev = inst_amp[idx - 1];
                    let frac = ((hi_level - prev) / (a - prev).max(1e-12)).clamp(0.0, 1.0);
                    t_90 = Some((idx - 1) as f64 + frac);
                } else {
                    t_90 = Some(0.0);
                }
                break;
            }
        }
        let rise_time_samples = match (t_10, t_90) {
            (Some(a), Some(b)) if b >= a => b - a,
            _ => win_len as f64,
        };

        let s_len = win_len - steady_start;
        let mut ph_slope = 0.0_f64;
        let mut ph_intercept = inst_phase_unwrapped[steady_start];
        if s_len >= 2 {
            let t_mean = 0.5 * ((steady_start + win_len - 1) as f64);
            let p_mean = inst_phase_unwrapped[steady_start..]
                .iter()
                .copied()
                .sum::<f64>()
                / (s_len as f64);
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for k in steady_start..win_len {
                let dt = (k as f64) - t_mean;
                num += dt * (inst_phase_unwrapped[k] - p_mean);
                den += dt * dt;
            }
            if den > 1e-18 {
                ph_slope = num / den;
            }
            ph_intercept = p_mean - ph_slope * t_mean;
        }
        let steady_freq = inst_freq_hz[steady_start..]
            .iter()
            .copied()
            .sum::<f64>()
            / (inst_freq_hz[steady_start..].len().max(1) as f64);

        let mut settling_samples = 0usize;
        let mut integrated_phase_error_rad = 0.0_f64;
        let mut peak_freq_excursion_hz = 0.0_f64;
        for k in 0..win_len {
            let amp_err = (inst_amp[k] - steady_amp).abs() / steady_amp;
            let expected_ph = ph_intercept + ph_slope * (k as f64);
            let ph_err = (inst_phase_unwrapped[k] - expected_ph).abs();
            let f_exc = (inst_freq_hz[k] - steady_freq).abs();
            if f_exc > peak_freq_excursion_hz {
                peak_freq_excursion_hz = f_exc;
            }
            if k < steady_start {
                integrated_phase_error_rad += ph_err;
            }
            if amp_err > 0.05 || ph_err > 0.15 {
                settling_samples = k + 1;
            }
        }

        TransientTrajectory {
            inst_amp,
            inst_phase_unwrapped,
            inst_freq_hz,
            turn_on_sample_idx,
            settling_samples,
            rise_time_samples,
            overshoot_ratio,
            peak_freq_excursion_hz,
            integrated_phase_error_rad,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hilbert_analytic_and_instantaneous_frequency() {
        let fs = 2_000_000.0;
        let f_tone = 125_000.0;
        let n = 256;
        let real_sig: Vec<f64> = (0..n)
            .map(|k| (TAU * f_tone * (k as f64) / fs).cos())
            .collect();
        let mut ext = TransientExtractor::new(TransientConfig::default());
        let analytic = ext.hilbert_analytic_real(&real_sig);
        assert_eq!(analytic.len(), n);

        let phases: Vec<f64> = analytic.iter().map(|z| z.im.atan2(z.re)).collect();
        let unwrapped = TransientExtractor::unwrap_phase(&phases);
        let inst_f = TransientExtractor::inst_freq_smoothed(&unwrapped, fs);
        let mid_avg: f64 = inst_f[48..208].iter().copied().sum::<f64>() / 160.0;
        assert!(
            (mid_avg - f_tone).abs() < 500.0,
            "inst freq {} vs {}",
            mid_avg,
            f_tone
        );
        for &z in &analytic[32..224] {
            assert!((z.norm() - 1.0).abs() < 0.05);
        }
    }

    #[test]
    fn test_turn_on_transient_ramp_and_overshoot() {
        let fs = 2_000_000.0;
        let n = 192;
        let mut samples = Vec::with_capacity(n);
        for k in 0..n {
            let t = k as f64;
            let env = 1.0 - (-t / 10.0).exp() + 0.25 * (-t / 15.0).exp() * (0.3 * t).sin();
            let ph = 0.05 * t + 0.4 * (-t / 12.0).exp();
            samples.push(Sample::new(env * ph.cos(), env * ph.sin()));
        }
        let mut ext = TransientExtractor::new(TransientConfig::default());
        let tr = ext.extract_transient(&samples, 1000, fs);
        assert_eq!(tr.inst_amp.len(), n);
        assert!(tr.rise_time_samples > 1.0 && tr.rise_time_samples < 40.0);
        assert!(tr.overshoot_ratio > 0.02);
        assert!(tr.settling_samples > 0);
    }
}
