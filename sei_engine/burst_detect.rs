use crate::types::{Burst, Sample};
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct BurstDetectorConfig {
    pub fs_hz: f64,
    pub energy_win: usize,
    pub kurtosis_win: usize,
    pub noise_block_len: usize,
    pub noise_history_blocks: usize,
    pub cfar_alpha: f64,
    pub kurtosis_thresh: f64,
    pub min_snr_db: f64,
    pub pre_guard_samples: usize,
    pub min_burst_samples: usize,
    pub max_burst_samples: usize,
    pub end_hangover_samples: usize,
    pub holdoff_samples: usize,
}

impl Default for BurstDetectorConfig {
    fn default() -> Self {
        Self {
            fs_hz: 2_000_000.0,
            energy_win: 16,
            kurtosis_win: 48,
            noise_block_len: 64,
            noise_history_blocks: 64,
            cfar_alpha: 6.0,
            kurtosis_thresh: 2.5,
            min_snr_db: 6.0,
            pre_guard_samples: 128,
            min_burst_samples: 128,
            max_burst_samples: 16384,
            end_hangover_samples: 32,
            holdoff_samples: 64,
        }
    }
}

pub struct BurstDetector {
    cfg: BurstDetectorConfig,
    noise_blocks: VecDeque<f64>,
    sort_scratch: Vec<f64>,
    powers_scratch: Vec<f64>,
    amps_scratch: Vec<f64>,
    noise_var: f64,
}

impl BurstDetector {
    pub fn new(mut cfg: BurstDetectorConfig) -> Self {
        cfg.energy_win = cfg.energy_win.max(4);
        cfg.kurtosis_win = cfg.kurtosis_win.max(8);
        cfg.noise_block_len = cfg.noise_block_len.max(16);
        cfg.noise_history_blocks = cfg.noise_history_blocks.max(8);
        cfg.min_burst_samples = cfg.min_burst_samples.max(16);
        cfg.max_burst_samples = cfg.max_burst_samples.max(cfg.min_burst_samples);
        let cap = cfg.noise_history_blocks;
        Self {
            cfg,
            noise_blocks: VecDeque::with_capacity(cap + 1),
            sort_scratch: Vec::with_capacity(cap + 1),
            powers_scratch: Vec::new(),
            amps_scratch: Vec::new(),
            noise_var: 1e-6,
        }
    }

    #[inline(always)]
    pub fn current_noise_var(&self) -> f64 {
        self.noise_var
    }

    fn update_noise_floor(&mut self, block_power: f64) {
        if !block_power.is_finite() || block_power <= 0.0 {
            return;
        }
        if self.noise_blocks.len() >= self.cfg.noise_history_blocks {
            self.noise_blocks.pop_front();
        }
        self.noise_blocks.push_back(block_power);
        self.sort_scratch.clear();
        self.sort_scratch.extend(self.noise_blocks.iter().copied());
        let len = self.sort_scratch.len();
        let q_idx = (len / 5).min(len - 1);
        let (_, nth, _) = self.sort_scratch.select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));
        self.noise_var = (*nth).max(1e-15);
    }

    fn bootstrap_noise_floor(&mut self, powers: &[f64]) {
        let bl = self.cfg.noise_block_len;
        if powers.len() < bl {
            let mean = powers.iter().copied().sum::<f64>() / (powers.len().max(1) as f64);
            self.noise_var = mean.max(1e-15);
            return;
        }
        let mut idx = 0;
        while idx + bl <= powers.len() {
            let mut sum = 0.0;
            for &p in &powers[idx..idx + bl] {
                sum += p;
            }
            self.update_noise_floor(sum / (bl as f64));
            idx += bl;
        }
    }

    fn refine_turn_on_edge(
        &self,
        powers: &[f64],
        cand_idx: usize,
        noise_var: f64,
    ) -> usize {
        let back = self.cfg.kurtosis_win + self.cfg.energy_win;
        let fwd = (self.cfg.energy_win * 4).max(32);
        let win_start = cand_idx.saturating_sub(back);
        let win_end = (cand_idx + fwd).min(powers.len());
        if win_end <= win_start + 4 {
            return cand_idx;
        }
        let post_start = (cand_idx + self.cfg.energy_win / 2).min(win_end.saturating_sub(1));
        let post_end = (post_start + self.cfg.energy_win * 2).min(win_end);
        let mut post_sum = 0.0;
        let post_len = (post_end - post_start).max(1);
        for &p in &powers[post_start..post_end] {
            post_sum += p;
        }
        let post_mean = (post_sum / (post_len as f64)).max(noise_var * 2.0);
        let mid_thresh = noise_var + 0.18 * (post_mean - noise_var);

        let mut best_idx = win_start;
        let mut best_score = f64::NEG_INFINITY;
        let mut suffix_sum = 0.0;
        for idx in (win_start..win_end).rev() {
            suffix_sum += powers[idx] - mid_thresh;
            if suffix_sum > best_score {
                best_score = suffix_sum;
                best_idx = idx;
            }
        }
        best_idx
    }

    pub fn detect_bursts(&mut self, samples: &[Sample], base_offset: usize) -> Vec<Burst> {
        let n = samples.len();
        if n < self.cfg.min_burst_samples + self.cfg.energy_win {
            return Vec::new();
        }
        let mut powers = std::mem::take(&mut self.powers_scratch);
        let mut amps = std::mem::take(&mut self.amps_scratch);
        powers.clear();
        amps.clear();
        powers.reserve(n);
        amps.reserve(n);
        for &s in samples {
            let p = s.norm_sqr();
            if p.is_finite() {
                powers.push(p);
                amps.push(p.sqrt());
            } else {
                powers.push(0.0);
                amps.push(0.0);
            }
        }
        if self.noise_blocks.is_empty() {
            self.bootstrap_noise_floor(&powers);
        }

        let we = self.cfg.energy_win;
        let wk = self.cfg.kurtosis_win;
        let we_f = we as f64;
        let wk_f = wk as f64;
        let bl = self.cfg.noise_block_len;

        let mut sum_p = 0.0_f64;
        let mut anchor = amps[0];
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut s4 = 0.0_f64;

        let mut block_acc = 0.0_f64;
        let mut block_cnt = 0usize;

        let min_snr_lin = 10.0_f64.powf(self.cfg.min_snr_db / 10.0);
        let trig_mult = self.cfg.cfar_alpha.max(min_snr_lin * 0.65);
        let low_mult = (trig_mult * 0.35).max(1.8);

        let mut bursts = Vec::new();
        let mut i = 0usize;
        let mut holdoff_until = 0usize;

        while i < n {
            let p_in = powers[i];
            let a_in = amps[i];

            sum_p += p_in;
            if i >= we {
                sum_p -= powers[i - we];
            }

            let d_in = a_in - anchor;
            let d_in2 = d_in * d_in;
            s1 += d_in;
            s2 += d_in2;
            s3 += d_in2 * d_in;
            s4 += d_in2 * d_in2;

            if i >= wk {
                let d_out = amps[i - wk] - anchor;
                let d_out2 = d_out * d_out;
                s1 -= d_out;
                s2 -= d_out2;
                s3 -= d_out2 * d_out;
                s4 -= d_out2 * d_out2;
            }

            if i > 0 && (i & 1023) == 0 && i >= wk {
                let start = i + 1 - wk;
                let mut m = 0.0;
                for &a in &amps[start..=i] {
                    m += a;
                }
                anchor = m / wk_f;
                s1 = 0.0;
                s2 = 0.0;
                s3 = 0.0;
                s4 = 0.0;
                for &a in &amps[start..=i] {
                    let d = a - anchor;
                    let d2 = d * d;
                    s1 += d;
                    s2 += d2;
                    s3 += d2 * d;
                    s4 += d2 * d2;
                }
                let e_start = i + 1 - we;
                sum_p = powers[e_start..=i].iter().copied().sum();
            }

            let mean_p = if i + 1 >= we {
                sum_p / we_f
            } else {
                sum_p / ((i + 1) as f64)
            };

            if i >= holdoff_until && mean_p < self.noise_var * trig_mult {
                block_acc += p_in;
                block_cnt += 1;
                if block_cnt == bl {
                    self.update_noise_floor(block_acc / (bl as f64));
                    block_acc = 0.0;
                    block_cnt = 0;
                }
            } else {
                block_acc = 0.0;
                block_cnt = 0;
            }

            if i >= wk.max(we) && i >= holdoff_until {
                let nv = self.noise_var;
                let ratio = mean_p / nv;
                let m1 = s1 / wk_f;
                let m2 = (s2 / wk_f - m1 * m1).max(1e-18);
                let m3 = s3 / wk_f - 3.0 * m1 * (s2 / wk_f) + 2.0 * m1 * m1 * m1;
                let m4 = (s4 / wk_f
                    - 4.0 * m1 * (s3 / wk_f)
                    + 6.0 * m1 * m1 * (s2 / wk_f)
                    - 3.0 * m1 * m1 * m1 * m1)
                    .max(0.0);
                let _ = m3;
                let kurt = m4 / (m2 * m2) - 3.0;

                let triggered = ratio >= trig_mult
                    || (ratio >= (trig_mult * 0.65) && kurt.abs() >= self.cfg.kurtosis_thresh);

                if triggered {
                    let turn_on = self.refine_turn_on_edge(&powers, i, nv);
                    let mut sustained = 0usize;
                    let mut hangover = 0usize;
                    let mut end_idx = (turn_on + self.cfg.min_burst_samples).min(n);
                    let mut active_p_sum = 0.0_f64;
                    let mut peak_p = 0.0_f64;
                    let max_end = (turn_on + self.cfg.max_burst_samples).min(n);
                    let mut j = turn_on;
                    let mut local_p = 0.0_f64;
                    let sub_w = we.min(8);

                    while j < max_end {
                        let pj = powers[j];
                        local_p += pj;
                        if j >= turn_on + sub_w {
                            local_p -= powers[j - sub_w];
                        }
                        let loc_mean = if j >= turn_on + sub_w {
                            local_p / (sub_w as f64)
                        } else {
                            local_p / ((j - turn_on + 1) as f64)
                        };

                        if loc_mean >= nv * low_mult {
                            sustained += 1;
                            hangover = 0;
                            end_idx = j + 1;
                            active_p_sum += pj;
                            if pj > peak_p {
                                peak_p = pj;
                            }
                        } else {
                            hangover += 1;
                            if hangover >= self.cfg.end_hangover_samples {
                                break;
                            }
                        }
                        j += 1;
                    }

                    let burst_len = end_idx.saturating_sub(turn_on);
                    if sustained >= self.cfg.min_burst_samples && burst_len >= self.cfg.min_burst_samples {
                        let sig_mean_p = active_p_sum / (sustained as f64);
                        let snr_lin = ((sig_mean_p - nv) / nv).max(1e-6);
                        let snr_db = 10.0 * snr_lin.log10();
                        if snr_db >= self.cfg.min_snr_db {
                            let pre_start = turn_on.saturating_sub(self.cfg.pre_guard_samples);
                            let pre_end = turn_on;
                            let _ = peak_p;
                            bursts.push(Burst {
                                start_idx: base_offset + turn_on,
                                end_idx: base_offset + end_idx,
                                pre_noise_start: base_offset + pre_start,
                                pre_noise_end: base_offset + pre_end,
                                fs_hz: self.cfg.fs_hz,
                                noise_var: nv,
                                snr_db,
                                samples: samples[turn_on..end_idx].to_vec(),
                                pre_noise: samples[pre_start..pre_end].to_vec(),
                            });
                            holdoff_until = end_idx + self.cfg.holdoff_samples;
                            i = end_idx.saturating_add(1);
                            if i < n {
                                let reset_start = i.saturating_sub(wk);
                                anchor = amps[reset_start];
                                s1 = 0.0;
                                s2 = 0.0;
                                s3 = 0.0;
                                s4 = 0.0;
                                for &a in &amps[reset_start..i] {
                                    let d = a - anchor;
                                    let d2 = d * d;
                                    s1 += d;
                                    s2 += d2;
                                    s3 += d2 * d;
                                    s4 += d2 * d2;
                                }
                                let e_reset = i.saturating_sub(we);
                                sum_p = powers[e_reset..i].iter().copied().sum();
                            }
                            continue;
                        }
                    }
                    holdoff_until = (i + we).min(n);
                }
            }
            i += 1;
        }
        self.powers_scratch = powers;
        self.amps_scratch = amps;
        bursts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn awgn(len: usize, sigma: f64, seed: &mut u64) -> Vec<Sample> {
        let mut out = Vec::with_capacity(len);
        let scale = sigma * std::f64::consts::FRAC_1_SQRT_2;
        for _ in 0..len {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((*seed >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((*seed >> 11) as f64) / ((1u64 << 53) as f64);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = TAU * u2;
            out.push(Sample::new(scale * r * theta.cos(), scale * r * theta.sin()));
        }
        out
    }

    #[test]
    fn test_exact_turn_on_edge_and_impulse_rejection() {
        let mut seed = 0xfeedfacecafebeef_u64;
        let mut buf = awgn(4000, 0.02, &mut seed);

        buf[350] += Sample::new(2.5, -1.8);
        buf[351] += Sample::new(1.9, 2.1);

        let true_start = 1200;
        let true_end = 2200;
        for n in true_start..true_end {
            let env = 1.0 - (-((n - true_start) as f64) / 8.0).exp();
            let phase = 0.13 * (n as f64);
            buf[n] += Sample::new(0.8 * env * phase.cos(), 0.8 * env * phase.sin());
        }

        let second_start = 2800;
        let second_end = 3400;
        for n in second_start..second_end {
            let phase = -0.21 * (n as f64);
            buf[n] += Sample::new(0.65 * phase.cos(), 0.65 * phase.sin());
        }

        let mut det = BurstDetector::new(BurstDetectorConfig::default());
        let bursts = det.detect_bursts(&buf, 0);
        assert_eq!(bursts.len(), 2, "expected 2 bursts, got {}", bursts.len());
        assert!((bursts[0].start_idx as isize - true_start as isize).abs() <= 4);
        assert!((bursts[1].start_idx as isize - second_start as isize).abs() <= 4);
        assert!(bursts[0].snr_db > 15.0);
        assert_eq!(bursts[0].pre_noise.len(), 128);
    }

    #[test]
    fn test_empty_and_short_inputs() {
        let mut det = BurstDetector::new(BurstDetectorConfig::default());
        assert!(det.detect_bursts(&[], 0).is_empty());
        assert!(det.detect_bursts(&vec![Sample::new(0.0, 0.0); 10], 0).is_empty());
    }
}
