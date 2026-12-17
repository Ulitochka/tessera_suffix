//! Fixed, uncalibrated Tessera cost policy for standalone tests and replay.

use crate::SuffixCost;

const DEFAULT_SEEDS: [f64; 16] = [
    0.0, 0.75, 0.72, 0.70, 0.70, 0.70, 0.68, 0.68, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65,
];

/// Fixed deterministic step-latency model in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostModel {
    pub base_ms: f64,
    pub per_row_ms: f64,
    pub draft_round_ms: f64,
    pub draft_each_ms: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        Self::dflash()
    }
}

impl CostModel {
    /// Default GB10 cost model for a DFlash drafter.
    pub const fn dflash() -> Self {
        Self {
            base_ms: 44.0,
            per_row_ms: 8.0,
            draft_round_ms: 6.0,
            draft_each_ms: 0.0,
        }
    }
}

impl SuffixCost for CostModel {
    fn verify_ms(&self, rows: usize) -> f64 {
        let rows = row_bucket(rows);
        let extra = rows.saturating_sub(1) as f64;
        self.base_ms + self.per_row_ms * extra
    }

    fn draft_ms(&self, drafted: usize) -> f64 {
        if drafted == 0 {
            return 0.0;
        }
        let extra = (drafted - 1) as f64;
        self.draft_round_ms + self.draft_each_ms * extra
    }
    fn cond(&self, position: usize, _log_probability: Option<f32>) -> f64 {
        DEFAULT_SEEDS[position.clamp(1, DEFAULT_SEEDS.len() - 1)]
    }
}

/// Rounds a launch row count up to compact buckets.
fn row_bucket(n: usize) -> usize {
    if n <= 9 {
        n.max(1)
    } else if n <= 16 {
        n.div_ceil(4) * 4
    } else if n <= 64 {
        n.div_ceil(8) * 8
    } else if n <= 256 {
        n.div_ceil(32) * 32
    } else if n <= 2048 {
        n.div_ceil(256) * 256
    } else {
        n.next_power_of_two()
    }
}
