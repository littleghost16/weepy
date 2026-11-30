pub mod burst_detect;
pub mod cfo_estimator;
pub mod db;
pub mod hilbert_huang;
pub mod iq_impairment;
pub mod matcher;
pub mod transient_extractor;

pub mod types {
    use clap::ValueEnum;
    use num_complex::Complex;
    use serde::{Deserialize, Serialize};

    pub type Sample = Complex<f64>;
    pub const FEATURE_DIM: usize = 32;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
    pub enum IqFormat {
        Cf32,
        Ci16,
        Cu8,
    }

    impl IqFormat {
        #[inline(always)]
        pub const fn bytes_per_sample(self) -> usize {
            match self {
                IqFormat::Cf32 => 8,
                IqFormat::Ci16 => 4,
                IqFormat::Cu8 => 2,
            }
        }
    }

    #[derive(Clone, Debug)]
    pub struct Burst {
        pub start_idx: usize,
        pub end_idx: usize,
        pub pre_noise_start: usize,
        pub pre_noise_end: usize,
        pub fs_hz: f64,
        pub noise_var: f64,
        pub snr_db: f64,
        pub samples: Vec<Sample>,
        pub pre_noise: Vec<Sample>,
    }

    #[derive(Clone, Debug)]
    pub struct CfoEstimate {
        pub coarse_cfo_hz: f64,
        pub fine_cfo_hz: f64,
        pub total_cfo_hz: f64,
        pub drift_hz_per_sec: f64,
        pub phase_residual_rad: f64,
        pub snr_db: f64,
        pub confidence: f64,
    }

    #[derive(Clone, Debug)]
    pub struct TransientFeatures {
        pub inst_amp: Vec<f64>,
        pub inst_phase_unwrapped: Vec<f64>,
        pub inst_freq_hz: Vec<f64>,
        pub turn_on_sample_idx: usize,
        pub settling_samples: usize,
        pub rise_time_samples: f64,
        pub overshoot_ratio: f64,
        pub peak_freq_excursion_hz: f64,
        pub integrated_phase_error_rad: f64,
        pub emd_imf_energies: Vec<f64>,
        pub emd_inst_freq_stats: Vec<f64>,
        pub embedding: Vec<f64>,
    }

    #[derive(Clone, Debug)]
    pub struct IqImpairment {
        pub gain_imbalance_db: f64,
        pub phase_skew_rad: f64,
        pub dc_offset_i: f64,
        pub dc_offset_q: f64,
        pub residual_evm_rms: f64,
        pub corrected_samples: Vec<Sample>,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    pub struct EmitterSignature {
        pub emitter_id: i64,
        pub label: Option<String>,
        pub feature_mean: Vec<f64>,
        pub inv_cov_matrix: Vec<f64>,
        pub cov_matrix: Vec<f64>,
        pub sample_count: u64,
        pub cfo_hz_mean: f64,
        pub iq_gain_db_mean: f64,
        pub iq_skew_rad_mean: f64,
        pub last_seen_unix_ms: i64,
    }
}

use crate::burst_detect::{BurstDetector, BurstDetectorConfig};
use crate::cfo_estimator::{CfoConfig, CfoEstimator};
use crate::db::SignatureDb;
use crate::hilbert_huang::{EmdConfig, EmdWorkspace};
use crate::iq_impairment::{IqImpairmentConfig, IqImpairmentSolver};
use crate::matcher::{EmitterMatcher, MatchDecision, MatcherConfig};
use crate::transient_extractor::{TransientConfig, TransientExtractor};
use crate::types::{Burst, CfoEstimate, EmitterSignature, IqFormat, Sample, TransientFeatures};
use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use memmap2::Mmap;
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tracing::{debug, info, warn};

const CU8_LUT: [f64; 256] = {
    let mut lut = [0.0_f64; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = (i as f64 - 127.5) * (1.0 / 127.5);
        i += 1;
    }
    lut
};

#[derive(Parser, Debug)]
#[command(name = "sei_engine", version, about = "Specific Emitter Identification DSP Engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    IngestFile {
        #[arg(long)]
        path: PathBuf,
        #[arg(long, value_enum, default_value_t = IqFormat::Cf32)]
        format: IqFormat,
        #[arg(long, default_value_t = 2_000_000.0)]
        fs: f64,
        #[arg(long, default_value_t = 915_000_000.0)]
        fc: f64,
        #[arg(long, default_value_t = 65536)]
        window_size: usize,
        #[arg(long, default_value_t = 32768)]
        step_size: usize,
        #[arg(long, default_value = "sei_signatures.db")]
        db: PathBuf,
        #[arg(long, default_value_t = 8.0)]
        min_snr_db: f64,
        #[arg(long, default_value_t = false)]
        auto_enroll: bool,
        #[arg(long, default_value_t = false)]
        parallel: bool,
        #[arg(long)]
        threshold: Option<f64>,
    },
    LiveSdr {
        #[arg(long, value_enum, default_value_t = IqFormat::Cu8)]
        format: IqFormat,
        #[arg(long, default_value_t = 2_000_000.0)]
        fs: f64,
        #[arg(long, default_value_t = 915_000_000.0)]
        fc: f64,
        #[arg(long, default_value_t = 65536)]
        window_size: usize,
        #[arg(long, default_value_t = 32768)]
        step_size: usize,
        #[arg(long, default_value = "sei_signatures.db")]
        db: PathBuf,
        #[arg(long, default_value_t = 8.0)]
        min_snr_db: f64,
        #[arg(long, default_value_t = false)]
        auto_enroll: bool,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long)]
        threshold: Option<f64>,
    },
    Enroll {
        #[arg(long)]
        path: PathBuf,
        #[arg(long, value_enum, default_value_t = IqFormat::Cf32)]
        format: IqFormat,
        #[arg(long, default_value_t = 2_000_000.0)]
        fs: f64,
        #[arg(long, default_value_t = 915_000_000.0)]
        fc: f64,
        #[arg(long)]
        label: String,
        #[arg(long, default_value = "sei_signatures.db")]
        db: PathBuf,
        #[arg(long, default_value_t = 8.0)]
        min_snr_db: f64,
        #[arg(long, default_value_t = 65536)]
        window_size: usize,
        #[arg(long, default_value_t = 32768)]
        step_size: usize,
        #[arg(long, default_value_t = false)]
        parallel: bool,
    },
    Identify {
        #[arg(long)]
        path: PathBuf,
        #[arg(long, value_enum, default_value_t = IqFormat::Cf32)]
        format: IqFormat,
        #[arg(long, default_value_t = 2_000_000.0)]
        fs: f64,
        #[arg(long, default_value_t = 915_000_000.0)]
        fc: f64,
        #[arg(long, default_value = "sei_signatures.db")]
        db: PathBuf,
        #[arg(long, default_value_t = 8.0)]
        min_snr_db: f64,
        #[arg(long, default_value_t = 3)]
        top_k: usize,
        #[arg(long, default_value_t = 65536)]
        window_size: usize,
        #[arg(long, default_value_t = 32768)]
        step_size: usize,
        #[arg(long, default_value_t = false)]
        parallel: bool,
        #[arg(long)]
        threshold: Option<f64>,
    },
    Inspect {
        #[arg(long, default_value = "sei_signatures.db")]
        db: PathBuf,
        #[arg(long)]
        emitter_id: Option<i64>,
        #[arg(long)]
        prune_below: Option<u64>,
        #[arg(long, default_value_t = false)]
        reset: bool,
    },
}

struct IqRingBuffer {
    buf: Vec<Sample>,
    head: usize,
    len: usize,
    cap: usize,
    total_written: usize,
}

impl IqRingBuffer {
    fn new(cap: usize) -> Self {
        let c = cap.max(1024);
        Self {
            buf: vec![Sample::new(0.0, 0.0); c],
            head: 0,
            len: 0,
            cap: c,
            total_written: 0,
        }
    }

    fn push_slice(&mut self, data: &[Sample]) -> usize {
        let mut dropped = 0usize;
        for &s in data {
            if self.len == self.cap {
                self.head = (self.head + 1) % self.cap;
                self.len -= 1;
                dropped += 1;
            }
            let write_idx = (self.head + self.len) % self.cap;
            self.buf[write_idx] = s;
            self.len += 1;
            self.total_written += 1;
        }
        dropped
    }

    fn copy_tail_into(&self, count: usize, dst: &mut Vec<Sample>) -> usize {
        dst.clear();
        let take = count.min(self.len);
        dst.reserve(take);
        let start_logical = self.len - take;
        let base_idx = self.total_written - take;
        for i in 0..take {
            let idx = (self.head + start_logical + i) % self.cap;
            dst.push(self.buf[idx]);
        }
        base_idx
    }
}

struct ExtractedBurstFeatures {
    burst: Burst,
    cfo: CfoEstimate,
    iq_gain_db: f64,
    iq_skew_rad: f64,
    iq_dc_i: f64,
    iq_dc_q: f64,
    iq_evm_rms: f64,
    transient: TransientFeatures,
}

struct PipelineContext {
    cfo: CfoEstimator,
    iq: IqImpairmentSolver,
    transient: TransientExtractor,
    emd: EmdWorkspace,
    derot_buf: Vec<Sample>,
    iq_buf: Vec<Sample>,
}

impl PipelineContext {
    fn new() -> Self {
        Self {
            cfo: CfoEstimator::new(CfoConfig::default()),
            iq: IqImpairmentSolver::new(IqImpairmentConfig::default()),
            transient: TransientExtractor::new(TransientConfig::default()),
            emd: EmdWorkspace::new(EmdConfig::default()),
            derot_buf: Vec::with_capacity(4096),
            iq_buf: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn is_clipped_with_rail(samples: &[Sample], rail: f64) -> bool {
        if samples.is_empty() {
            return true;
        }
        let mut clipped = 0usize;
        let max_allowed = (samples.len() / 100).max(1);
        for &z in samples {
            if !z.re.is_finite()
                || !z.im.is_finite()
                || z.re.abs() >= rail
                || z.im.abs() >= rail
            {
                clipped += 1;
                if clipped > max_allowed {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn is_clipped(samples: &[Sample]) -> bool {
        Self::is_clipped_with_rail(samples, 0.995)
    }

    #[inline]
    fn is_clipped_for_format(samples: &[Sample], format: IqFormat) -> bool {
        match format {
            IqFormat::Cu8 | IqFormat::Ci16 => Self::is_clipped_with_rail(samples, 0.995),
            IqFormat::Cf32 => Self::is_clipped_with_rail(samples, 1e6),
        }
    }

    fn process_burst(&mut self, burst: Burst, format: IqFormat) -> Option<ExtractedBurstFeatures> {
        if Self::is_clipped_for_format(&burst.samples, format) {
            debug!(start_idx = burst.start_idx, "rejected clipped burst");
            return None;
        }

        let cfo = self.cfo.estimate(&burst.samples, burst.fs_hz, burst.snr_db);
        CfoEstimator::derotate_into(
            &burst.samples,
            cfo.total_cfo_hz,
            burst.fs_hz,
            0.0,
            &mut self.derot_buf,
        );

        let (gain_db, skew_rad, dc_i, dc_q, evm) =
            self.iq
                .estimate_and_compensate_into(&self.derot_buf, &burst.pre_noise, &mut self.iq_buf);

        let traj = self.transient.extract_transient(
            &self.iq_buf,
            burst.start_idx,
            burst.fs_hz,
        );

        let iq_summary = crate::types::IqImpairment {
            gain_imbalance_db: gain_db,
            phase_skew_rad: skew_rad,
            dc_offset_i: dc_i,
            dc_offset_q: dc_q,
            residual_evm_rms: evm,
            corrected_samples: Vec::new(),
        };

        let transient = self.emd.build_transient_features(
            &mut self.transient,
            &traj,
            &cfo,
            &iq_summary,
            burst.fs_hz,
        );

        Some(ExtractedBurstFeatures {
            burst,
            cfo,
            iq_gain_db: gain_db,
            iq_skew_rad: skew_rad,
            iq_dc_i: dc_i,
            iq_dc_q: dc_q,
            iq_evm_rms: evm,
            transient,
        })
    }
}

fn decode_iq_bytes(bytes: &[u8], format: IqFormat, out: &mut Vec<Sample>) {
    out.clear();
    let bps = format.bytes_per_sample();
    let count = bytes.len() / bps;
    out.reserve(count);
    match format {
        IqFormat::Cu8 => {
            for chunk in bytes.chunks_exact(2) {
                let i = CU8_LUT[chunk[0] as usize];
                let q = CU8_LUT[chunk[1] as usize];
                out.push(Sample::new(i, q));
            }
        }
        IqFormat::Ci16 => {
            const SCALE: f64 = 1.0 / 32768.0;
            for chunk in bytes.chunks_exact(4) {
                let i = i16::from_le_bytes([chunk[0], chunk[1]]) as f64 * SCALE;
                let q = i16::from_le_bytes([chunk[2], chunk[3]]) as f64 * SCALE;
                out.push(Sample::new(i, q));
            }
        }
        IqFormat::Cf32 => {
            for chunk in bytes.chunks_exact(8) {
                let i = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                let q = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as f64;
                out.push(Sample::new(i, q));
            }
        }
    }
}

fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn make_detector(fs_hz: f64, min_snr_db: f64) -> BurstDetector {
    let mut cfg = BurstDetectorConfig::default();
    cfg.fs_hz = fs_hz;
    cfg.min_snr_db = min_snr_db;
    BurstDetector::new(cfg)
}

fn extract_from_mmap_sequential(
    mmap: &[u8],
    format: IqFormat,
    fs_hz: f64,
    min_snr_db: f64,
    window_size: usize,
    step_size: usize,
) -> Vec<ExtractedBurstFeatures> {
    let bps = format.bytes_per_sample();
    let total_samples = mmap.len() / bps;
    if total_samples == 0 {
        return Vec::new();
    }
    let step = step_size.max(1024);
    let win = window_size.max(step + 2048);
    let pre_roll = 512usize;
    let ring_cap = win + pre_roll + 16384;

    let mut ring = IqRingBuffer::new(ring_cap);
    let mut decode_buf = Vec::with_capacity(step);
    let mut work_buf = Vec::with_capacity(win);
    let mut detector = make_detector(fs_hz, min_snr_db);
    let mut ctx = PipelineContext::new();
    let mut results = Vec::new();
    let mut last_accepted_end = 0usize;

    let mut sample_offset = 0usize;
    while sample_offset < total_samples {
        let take = step.min(total_samples - sample_offset);
        let byte_start = sample_offset * bps;
        let byte_end = byte_start + take * bps;
        decode_iq_bytes(&mmap[byte_start..byte_end], format, &mut decode_buf);
        ring.push_slice(&decode_buf);
        let base_idx = ring.copy_tail_into(win, &mut work_buf);

        let bursts = detector.detect_bursts(&work_buf, base_idx);
        for b in bursts {
            if b.start_idx < last_accepted_end {
                continue;
            }
            if b.end_idx + 64 >= base_idx + work_buf.len() && sample_offset + take < total_samples {
                continue;
            }
            last_accepted_end = b.end_idx;
            if let Some(feat) = ctx.process_burst(b, format) {
                results.push(feat);
            }
        }
        sample_offset += take;
    }
    results
}

fn extract_from_mmap_parallel(
    mmap: &[u8],
    format: IqFormat,
    fs_hz: f64,
    min_snr_db: f64,
    window_size: usize,
    step_size: usize,
) -> Vec<ExtractedBurstFeatures> {
    let bps = format.bytes_per_sample();
    let total_samples = mmap.len() / bps;
    let macro_step = (window_size.max(step_size) * 8).max(262_144);
    let overlap = 20_480usize;
    if total_samples <= macro_step {
        return extract_from_mmap_sequential(mmap, format, fs_hz, min_snr_db, window_size, step_size);
    }

    let mut ranges = Vec::new();
    let mut s = 0usize;
    while s < total_samples {
        let e = (s + macro_step + overlap).min(total_samples);
        let owner_start = if s == 0 { 0 } else { s + 256 };
        let owner_end = if e == total_samples {
            total_samples
        } else {
            s + macro_step + 256
        };
        ranges.push((s, e, owner_start, owner_end));
        if e == total_samples {
            break;
        }
        s += macro_step;
    }

    let mut chunks: Vec<Vec<ExtractedBurstFeatures>> = ranges
        .par_iter()
        .map(|&(start_s, end_s, owner_start, owner_end)| {
            let byte_start = start_s * bps;
            let byte_end = end_s * bps;
            let mut samples = Vec::with_capacity(end_s - start_s);
            decode_iq_bytes(&mmap[byte_start..byte_end], format, &mut samples);
            let mut det = make_detector(fs_hz, min_snr_db);
            let mut ctx = PipelineContext::new();
            let bursts = det.detect_bursts(&samples, start_s);
            let mut out = Vec::new();
            for b in bursts {
                if b.start_idx < owner_start || b.start_idx >= owner_end {
                    continue;
                }
                if end_s < total_samples && b.end_idx + 64 >= end_s {
                    continue;
                }
                if let Some(feat) = ctx.process_burst(b, format) {
                    out.push(feat);
                }
            }
            out
        })
        .collect();

    let mut flat = Vec::new();
    for mut c in chunks.drain(..) {
        flat.append(&mut c);
    }
    flat.sort_by_key(|f| f.burst.start_idx);

    let mut deduped: Vec<ExtractedBurstFeatures> = Vec::with_capacity(flat.len());
    let mut last_end = 0usize;
    for item in flat {
        if item.burst.start_idx < last_end {
            continue;
        }
        last_end = item.burst.end_idx;
        deduped.push(item);
    }
    deduped
}

fn persist_extracted_stream(
    db: &mut SignatureDb,
    matcher: &mut EmitterMatcher,
    emitters: &mut Vec<EmitterSignature>,
    extracted: &[ExtractedBurstFeatures],
    fc_hz: f64,
    auto_enroll: bool,
    forced_label: Option<&str>,
) -> Result<(usize, usize, usize)> {
    let mut matched_cnt = 0usize;
    let mut enrolled_cnt = 0usize;
    let mut unknown_cnt = 0usize;

    for item in extracted {
        let ts = now_unix_ms();
        let x = &item.transient.embedding;
        if let Some(lbl) = forced_label {
            if let Some(sig) = emitters.iter_mut().find(|e| e.label.as_deref() == Some(lbl)) {
                let cand = matcher.score_candidate(x, sig)?;
                matcher.update_signature(
                    sig,
                    x,
                    item.cfo.total_cfo_hz,
                    item.iq_gain_db,
                    item.iq_skew_rad,
                    ts,
                )?;
                db.record_observation_and_update(
                    sig,
                    ts,
                    fc_hz,
                    item.burst.fs_hz,
                    item.burst.snr_db,
                    item.cfo.total_cfo_hz,
                    Some(cand.mahalanobis_dist),
                    Some(cand.cosine_sim),
                    x,
                )?;
                matched_cnt += 1;
            } else {
                let mut sig = matcher.new_signature(
                    0,
                    Some(lbl.to_string()),
                    x,
                    item.cfo.total_cfo_hz,
                    item.iq_gain_db,
                    item.iq_skew_rad,
                    ts,
                )?;
                let eid = db.insert_emitter(&sig)?;
                sig.emitter_id = eid;
                db.record_observation_and_update(
                    &sig,
                    ts,
                    fc_hz,
                    item.burst.fs_hz,
                    item.burst.snr_db,
                    item.cfo.total_cfo_hz,
                    Some(0.0),
                    Some(1.0),
                    x,
                )?;
                emitters.push(sig);
                enrolled_cnt += 1;
            }
            continue;
        }

        match matcher.classify(x, emitters)? {
            MatchDecision::Matched(cand) => {
                if let Some(sig) = emitters.iter_mut().find(|e| e.emitter_id == cand.emitter_id) {
                    if cand.confidence >= matcher.config().min_update_confidence {
                        matcher.update_signature(
                            sig,
                            x,
                            item.cfo.total_cfo_hz,
                            item.iq_gain_db,
                            item.iq_skew_rad,
                            ts,
                        )?;
                    }
                    db.record_observation_and_update(
                        sig,
                        ts,
                        fc_hz,
                        item.burst.fs_hz,
                        item.burst.snr_db,
                        item.cfo.total_cfo_hz,
                        Some(cand.mahalanobis_dist),
                        Some(cand.cosine_sim),
                        x,
                    )?;
                }
                matched_cnt += 1;
            }
            MatchDecision::Unknown { best_candidate } => {
                if auto_enroll {
                    let mut sig = matcher.new_signature(
                        0,
                        None,
                        x,
                        item.cfo.total_cfo_hz,
                        item.iq_gain_db,
                        item.iq_skew_rad,
                        ts,
                    )?;
                    let eid = db.insert_emitter(&sig)?;
                    sig.emitter_id = eid;
                    db.record_observation_and_update(
                        &sig,
                        ts,
                        fc_hz,
                        item.burst.fs_hz,
                        item.burst.snr_db,
                        item.cfo.total_cfo_hz,
                        best_candidate.as_ref().map(|b| b.mahalanobis_dist),
                        best_candidate.as_ref().map(|b| b.cosine_sim),
                        x,
                    )?;
                    emitters.push(sig);
                    enrolled_cnt += 1;
                } else {
                    unknown_cnt += 1;
                }
            }
        }
    }
    Ok((matched_cnt, enrolled_cnt, unknown_cnt))
}

fn run_live_stream<R: Read>(
    mut reader: R,
    format: IqFormat,
    fs_hz: f64,
    fc_hz: f64,
    window_size: usize,
    step_size: usize,
    min_snr_db: f64,
    auto_enroll: bool,
    db: &mut SignatureDb,
    matcher: &mut EmitterMatcher,
) -> Result<()> {
    let bps = format.bytes_per_sample();
    let step = step_size.max(1024);
    let win = window_size.max(step + 2048);
    let chunk_bytes = step * bps;

    let mut byte_buf = vec![0u8; chunk_bytes];
    let mut ring = IqRingBuffer::new(win + 16384);
    let mut decode_buf = Vec::with_capacity(step);
    let mut work_buf = Vec::with_capacity(win);
    let mut detector = make_detector(fs_hz, min_snr_db);
    let mut ctx = PipelineContext::new();
    let mut emitters = db.load_all_emitters()?;

    let mut total_samples_read = 0usize;
    let mut total_dropped_samples = 0usize;
    let mut last_accepted_end = 0usize;
    let start_time = Instant::now();
    let mut valid_bytes = 0usize;

    loop {
        let mut eof = false;
        while valid_bytes < chunk_bytes {
            let n_read = reader.read(&mut byte_buf[valid_bytes..])?;
            if n_read == 0 {
                eof = true;
                break;
            }
            valid_bytes += n_read;
        }
        if valid_bytes < bps && eof {
            break;
        }
        let aligned_bytes = (valid_bytes / bps) * bps;
        let rem = valid_bytes - aligned_bytes;

        if aligned_bytes > 0 {
            decode_iq_bytes(&byte_buf[..aligned_bytes], format, &mut decode_buf);
            total_samples_read += decode_buf.len();
            let dropped = ring.push_slice(&decode_buf);
            total_dropped_samples += dropped;

            let base_idx = ring.copy_tail_into(win, &mut work_buf);
            let bursts = detector.detect_bursts(&work_buf, base_idx);
            let mut batch = Vec::new();
            for b in bursts {
                if b.start_idx < last_accepted_end {
                    continue;
                }
                if !eof && b.end_idx + 64 >= base_idx + work_buf.len() {
                    continue;
                }
                last_accepted_end = b.end_idx;
                if let Some(feat) = ctx.process_burst(b, format) {
                    batch.push(feat);
                }
            }

            if !batch.is_empty() {
                let (m, e, u) = persist_extracted_stream(
                    db,
                    matcher,
                    &mut emitters,
                    &batch,
                    fc_hz,
                    auto_enroll,
                    None,
                )?;
                info!(matched = m, enrolled = e, unknown = u, "live batch processed");
            }
        }

        if rem > 0 {
            byte_buf.copy_within(aligned_bytes..valid_bytes, 0);
        }
        valid_bytes = rem;

        let elapsed = start_time.elapsed().as_secs_f64();
        let stream_secs = (total_samples_read as f64) / fs_hz.max(1.0);
        if elapsed > stream_secs + 0.25 && total_samples_read > step * 4 {
            warn!(
                elapsed_s = elapsed,
                stream_s = stream_secs,
                dropped_samples = total_dropped_samples,
                "live processing falling behind sample rate"
            );
        }

        if eof {
            break;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::IngestFile {
            path,
            format,
            fs,
            fc,
            window_size,
            step_size,
            db: db_path,
            min_snr_db,
            auto_enroll,
            parallel,
            threshold,
        } => {
            if fs <= 0.0 || !fs.is_finite() {
                bail!("invalid sample rate fs={}", fs);
            }
            let file = File::open(&path)
                .with_context(|| format!("failed to open IQ file {}", path.display()))?;
            let mmap = unsafe { Mmap::map(&file)? };
            let t0 = Instant::now();
            let extracted = if parallel {
                extract_from_mmap_parallel(&mmap, format, fs, min_snr_db, window_size, step_size)
            } else {
                extract_from_mmap_sequential(&mmap, format, fs, min_snr_db, window_size, step_size)
            };
            let mut db = SignatureDb::open(&db_path)?;
            let mut mcfg = MatcherConfig::default();
            if let Some(th) = threshold {
                mcfg.mahalanobis_threshold = th;
            }
            let mut matcher = EmitterMatcher::new(mcfg);
            let mut emitters = db.load_all_emitters()?;
            let (matched, enrolled, unknown) = persist_extracted_stream(
                &mut db,
                &mut matcher,
                &mut emitters,
                &extracted,
                fc,
                auto_enroll,
                None,
            )?;
            println!(
                "ingest-file complete: bursts={} matched={} enrolled={} unknown={} elapsed_ms={:.2}",
                extracted.len(),
                matched,
                enrolled,
                unknown,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Commands::LiveSdr {
            format,
            fs,
            fc,
            window_size,
            step_size,
            db: db_path,
            min_snr_db,
            auto_enroll,
            input,
            threshold,
        } => {
            if fs <= 0.0 || !fs.is_finite() {
                bail!("invalid sample rate fs={}", fs);
            }
            let mut db = SignatureDb::open(&db_path)?;
            let mut mcfg = MatcherConfig::default();
            if let Some(th) = threshold {
                mcfg.mahalanobis_threshold = th;
            }
            let mut matcher = EmitterMatcher::new(mcfg);
            if let Some(p) = input {
                let f = File::open(&p)?;
                run_live_stream(
                    BufReader::with_capacity(262_144, f),
                    format,
                    fs,
                    fc,
                    window_size,
                    step_size,
                    min_snr_db,
                    auto_enroll,
                    &mut db,
                    &mut matcher,
                )?;
            } else {
                let stdin = io::stdin();
                run_live_stream(
                    BufReader::with_capacity(262_144, stdin.lock()),
                    format,
                    fs,
                    fc,
                    window_size,
                    step_size,
                    min_snr_db,
                    auto_enroll,
                    &mut db,
                    &mut matcher,
                )?;
            }
        }
        Commands::Enroll {
            path,
            format,
            fs,
            fc,
            label,
            db: db_path,
            min_snr_db,
            window_size,
            step_size,
            parallel,
        } => {
            if fs <= 0.0 || !fs.is_finite() {
                bail!("invalid sample rate fs={}", fs);
            }
            let file = File::open(&path)
                .with_context(|| format!("failed to open IQ file {}", path.display()))?;
            let mmap = unsafe { Mmap::map(&file)? };
            let extracted = if parallel {
                extract_from_mmap_parallel(&mmap, format, fs, min_snr_db, window_size, step_size)
            } else {
                extract_from_mmap_sequential(&mmap, format, fs, min_snr_db, window_size, step_size)
            };
            let mut db = SignatureDb::open(&db_path)?;
            let mut matcher = EmitterMatcher::new(MatcherConfig::default());
            let mut emitters = db.load_all_emitters()?;
            let (matched, enrolled, _) = persist_extracted_stream(
                &mut db,
                &mut matcher,
                &mut emitters,
                &extracted,
                fc,
                true,
                Some(&label),
            )?;
            println!(
                "enroll complete: label={} bursts={} updated={} created={}",
                label,
                extracted.len(),
                matched,
                enrolled
            );
        }
        Commands::Identify {
            path,
            format,
            fs,
            fc,
            db: db_path,
            min_snr_db,
            top_k,
            window_size,
            step_size,
            parallel,
            threshold,
        } => {
            let _ = fc;
            if fs <= 0.0 || !fs.is_finite() {
                bail!("invalid sample rate fs={}", fs);
            }
            let file = File::open(&path)
                .with_context(|| format!("failed to open IQ file {}", path.display()))?;
            let mmap = unsafe { Mmap::map(&file)? };
            let extracted = if parallel {
                extract_from_mmap_parallel(&mmap, format, fs, min_snr_db, window_size, step_size)
            } else {
                extract_from_mmap_sequential(&mmap, format, fs, min_snr_db, window_size, step_size)
            };
            let db = SignatureDb::open(&db_path)?;
            let emitters = db.load_all_emitters()?;
            let mut mcfg = MatcherConfig::default();
            if let Some(th) = threshold {
                mcfg.mahalanobis_threshold = th;
            }
            let mut matcher = EmitterMatcher::new(mcfg);
            for (idx, item) in extracted.iter().enumerate() {
                let decision = matcher.classify(&item.transient.embedding, &emitters)?;
                let ranked = matcher.ranked_candidates(&item.transient.embedding, &emitters)?;
                println!(
                    "burst[{idx}] start={} snr_db={:.2} cfo_hz={:.2} iq_gain_db={:.3} iq_skew_rad={:.4} evm={:.4}",
                    item.burst.start_idx,
                    item.burst.snr_db,
                    item.cfo.total_cfo_hz,
                    item.iq_gain_db,
                    item.iq_skew_rad,
                    item.iq_evm_rms
                );
                match decision {
                    MatchDecision::Matched(m) => println!(
                        "  decision=MATCHED emitter_id={} label={:?} d_M={:.3} cos={:.4} conf={:.3}",
                        m.emitter_id, m.label, m.mahalanobis_dist, m.cosine_sim, m.confidence
                    ),
                    MatchDecision::Unknown { best_candidate } => println!(
                        "  decision=UNKNOWN best={:?}",
                        best_candidate.map(|b| (b.emitter_id, b.mahalanobis_dist, b.cosine_sim))
                    ),
                }
                for (r_idx, cand) in ranked.iter().take(top_k.max(1)).enumerate() {
                    println!(
                        "    rank[{r_idx}] id={} label={:?} d_M={:.3} cos={:.4} conf={:.3}",
                        cand.emitter_id, cand.label, cand.mahalanobis_dist, cand.cosine_sim, cand.confidence
                    );
                }
            }
        }
        Commands::Inspect {
            db: db_path,
            emitter_id,
            prune_below,
            reset,
        } => {
            let mut db = SignatureDb::open(&db_path)?;
            if reset {
                let deleted = db.prune_or_reset(None)?;
                println!("reset database: deleted_emitters={}", deleted);
                return Ok(());
            }
            if let Some(min_obs) = prune_below {
                let deleted = db.prune_or_reset(Some(min_obs))?;
                println!("pruned emitters with obs < {}: deleted={}", min_obs, deleted);
            }
            if let Some(eid) = emitter_id {
                let obs = db.list_observations_for_emitter(eid, 50)?;
                for o in obs {
                    println!(
                        "obs id={} emitter_id={} ts_ms={} fc_hz={:.1} fs_hz={:.1} snr_db={:.2} cfo_hz={:.2} d_M={:?} cos={:?}",
                        o.id,
                        o.emitter_id,
                        o.captured_at_ms,
                        o.center_freq_hz,
                        o.sample_rate_hz,
                        o.snr_db,
                        o.cfo_hz,
                        o.mahalanobis_dist,
                        o.cosine_sim
                    );
                }
            } else {
                let summaries = db.list_emitters()?;
                for s in summaries {
                    println!(
                        "emitter id={} label={:?} obs={} cfo_mean_hz={:.2} iq_gain_db={:.3} iq_skew_rad={:.4} last_seen_ms={}",
                        s.id,
                        s.label,
                        s.observation_count,
                        s.cfo_hz_mean,
                        s.iq_gain_db_mean,
                        s.iq_skew_rad_mean,
                        s.last_seen_ms
                    );
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn synth_emitter_capture(
        cfo_hz: f64,
        iq_gain: f64,
        iq_skew: f64,
        tau_env: f64,
        n_bursts: usize,
    ) -> Vec<u8> {
        let fs = 2_000_000.0;
        let mut samples = Vec::with_capacity(n_bursts * 1800 + 800);
        for _ in 0..500 {
            samples.push(Sample::new(0.003, -0.002));
        }
        for b in 0..n_bursts {
            for k in 0..700 {
                let n = k as f64;
                let env = 0.65 * (1.0 - (-n / tau_env).exp() + 0.12 * (-n / (tau_env * 1.4)).exp() * (0.35 * n).sin());
                let ph = TAU * cfo_hz * n / fs + 0.2 * (-n / tau_env).exp() + 0.1 * (b as f64);
                let si = env * ph.cos();
                let sq = env * ph.sin();
                let ii = iq_gain * si + 0.01;
                let qq = iq_skew.sin() * si + iq_skew.cos() * sq - 0.01;
                samples.push(Sample::new(ii, qq));
            }
            for k in 0..500 {
                let n = (k as f64) * 0.7;
                samples.push(Sample::new(0.002 * n.sin(), 0.002 * n.cos()));
            }
        }
        let mut bytes = Vec::with_capacity(samples.len() * 8);
        for s in samples {
            bytes.extend_from_slice(&(s.re as f32).to_le_bytes());
            bytes.extend_from_slice(&(s.im as f32).to_le_bytes());
        }
        bytes
    }

    #[test]
    fn test_end_to_end_pipeline_enroll_and_identify() -> Result<()> {
        let bytes_tx1 = synth_emitter_capture(12_500.0, 1.12, 0.08, 10.0, 4);
        let bytes_tx2 = synth_emitter_capture(-22_000.0, 0.90, -0.09, 26.0, 4);

        let ext1 = extract_from_mmap_sequential(
            &bytes_tx1,
            IqFormat::Cf32,
            2_000_000.0,
            10.0,
            4096,
            2048,
        );
        let ext2 = extract_from_mmap_sequential(
            &bytes_tx2,
            IqFormat::Cf32,
            2_000_000.0,
            10.0,
            4096,
            2048,
        );
        assert!(ext1.len() >= 2);
        assert!(ext2.len() >= 2);

        let mut db = SignatureDb::open_in_memory()?;
        let mut matcher = EmitterMatcher::new(MatcherConfig::default());
        let mut emitters = Vec::new();

        persist_extracted_stream(
            &mut db,
            &mut matcher,
            &mut emitters,
            &ext1[..ext1.len() - 1],
            915e6,
            true,
            Some("tx_one"),
        )?;
        persist_extracted_stream(
            &mut db,
            &mut matcher,
            &mut emitters,
            &ext2[..ext2.len() - 1],
            915e6,
            true,
            Some("tx_two"),
        )?;

        let test_q1 = &ext1[ext1.len() - 1];
        let dec1 = matcher.classify(&test_q1.transient.embedding, &emitters)?;
        match dec1 {
            MatchDecision::Matched(m) => assert_eq!(m.label.as_deref(), Some("tx_one")),
            MatchDecision::Unknown { best_candidate } => {
                panic!("expected tx_one, got unknown {:?}", best_candidate)
            }
        }

        let test_q2 = &ext2[ext2.len() - 1];
        let dec2 = matcher.classify(&test_q2.transient.embedding, &emitters)?;
        match dec2 {
            MatchDecision::Matched(m) => assert_eq!(m.label.as_deref(), Some("tx_two")),
            MatchDecision::Unknown { best_candidate } => {
                panic!("expected tx_two, got unknown {:?}", best_candidate)
            }
        }
        Ok(())
    }

    #[test]
    fn test_clipping_guardrail_and_cu8_decode() {
        let raw = [128u8, 128u8, 255u8, 0u8];
        let mut out = Vec::new();
        decode_iq_bytes(&raw, IqFormat::Cu8, &mut out);
        assert_eq!(out.len(), 2);
        assert!(out[0].re.abs() < 0.01);
        assert!(out[1].re > 0.99);
        assert!(out[1].im < -0.99);

        let clipped = vec![Sample::new(1.0, 0.0); 100];
        assert!(PipelineContext::is_clipped(&clipped));
    }
}
