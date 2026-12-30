//! Version 1 dynamic sidecar and low-rank conditioning for FP32 TDT.
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::kernels::{gemm, tanh, Linear, Packed, Weight};

const HEADER: usize = 24;
const BAD_FORMAT: &str = "M3 sidecar: invalid header or version";
const BAD_SHAPE: &str = "M3 sidecar: incompatible dimensions or length";
const BAD_VALUES: &str = "M3 sidecar: non-finite weights or invalid gate";

pub(super) struct Dynamic {
    pub(super) acoustic: Linear,
    pub(super) history: Linear,
    bias: Vec<f32>,
    mixed: Packed,
    gate: f32,
    proof: Option<[AtomicUsize; 2]>,
}

impl Dynamic {
    pub(super) fn from_sidecar(
        payload: &[u8], acoustic_dim: usize, predictor_dim: usize, decoder: &Linear,
    ) -> Result<Self, &'static str> {
        let Weight::F32(dec) = &decoder.w else {
            return Err("M3 sidecar: an FP32 joiner is required");
        };
        if payload.len() < HEADER || &payload[..4] != b"MDYN" {
            return Err(BAD_FORMAT);
        }
        let u32_at = |start: usize| u32::from_le_bytes(payload[start..start + 4].try_into().unwrap());
        if u32_at(4) != 1 {
            return Err(BAD_FORMAT);
        }
        let (rank, a_dim, p_dim) = (u32_at(8) as usize, u32_at(12) as usize, u32_at(16) as usize);
        let gate = f32::from_bits(u32_at(20));
        if !(1..=64).contains(&rank) || (a_dim, p_dim) != (acoustic_dim, predictor_dim) || p_dim != dec.k {
            return Err(BAD_SHAPE);
        }
        if !gate.is_finite() || !(0.0 < gate && gate <= 1.0) {
            return Err(BAD_VALUES);
        }
        let a_end = rank * a_dim;
        let h_end = a_end + rank * p_dim;
        let b_end = h_end + rank;
        let last = b_end + p_dim * rank;
        if payload.len() != HEADER + 4 * last {
            return Err(BAD_SHAPE);
        }
        let values: Vec<f32> = payload[HEADER..].chunks_exact(4).map(|bytes| {
            f32::from_le_bytes(bytes.try_into().unwrap())
        }).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(BAD_VALUES);
        }
        let acoustic = Linear {
            w: Weight::F32(Packed::from_rows(&values[..a_end], rank, a_dim)),
            b: None,
        };
        let history = Linear {
            w: Weight::F32(Packed::from_rows(&values[a_end..h_end], rank, p_dim)),
            b: None,
        };
        // Compute W_dec * O once. W_dec's bias belongs to the existing path only.
        let out = &values[b_end..last];
        let mut transposed = vec![0.0; p_dim * rank];
        for j in 0..p_dim {
            for k in 0..rank {
                transposed[k * p_dim + j] = out[j * rank + k];
            }
        }
        let combined = gemm(&transposed, rank, dec, None);
        if combined.iter().any(|v| !v.is_finite()) {
            return Err(BAD_VALUES);
        }
        let mixed = Packed::from_cols(&combined, rank, dec.n);
        Ok(Self { acoustic, history, bias: values[h_end..b_end].to_vec(), mixed, gate, proof: None })
    }

    pub(super) fn rank(&self) -> usize {
        self.bias.len()
    }

    pub(super) fn enable_proof(&mut self) {
        self.proof = Some([AtomicUsize::new(0), AtomicUsize::new(0)]);
    }

    pub(super) fn decode_counts(&self) -> Option<[usize; 2]> {
        self.proof.as_ref().map(|counts| counts.each_ref().map(|n| n.load(Ordering::Relaxed)))
    }

    pub(super) fn note_greedy(&self) {
        if let Some(counts) = &self.proof {
            counts[0].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_beam(&self, rows: usize) {
        if let Some(counts) = &self.proof {
            counts[1].fetch_add(rows, Ordering::Relaxed);
        }
    }

    /// Compute only the active rows at one encoder time. Each history row belongs
    /// to its own beam hypothesis and was cached when that hypothesis advanced.
    pub(super) fn residual<'x>(
        &self, acoustic: &[f32], histories: impl Iterator<Item = &'x [f32]>, count: usize,
    ) -> Vec<f32> {
        let mut ctx = Vec::with_capacity(count * self.rank());
        for history in histories {
            debug_assert_eq!(history.len(), self.rank());
            ctx.extend(acoustic.iter().zip(history).zip(&self.bias)
                .map(|((&a, &h), &b)| tanh((a + h) + b)));
        }
        let mut result = gemm(&ctx, count, &self.mixed, None);
        result.iter_mut().for_each(|v| *v *= self.gate);
        result
    }
}
