//! Adaptive suffix-match drafting from Tessera PR #2848 (MIT).

use std::collections::HashMap;

/// Cost and draft-confidence estimates supplied by the inference engine.
pub trait SuffixCost {
    /// Latency of a target verification launch including the next-token row.
    fn verify_ms(&self, rows: usize) -> f64;
    /// Latency of the external draft launch for the proposed tokens.
    fn draft_ms(&self, drafted: usize) -> f64;
    /// Conditional acceptance probability for a 1-based external draft position.
    fn cond(&self, position: usize, log_probability: Option<f32>) -> f64;
}

/// Initial cold-start suffix extension length.
const PROBE_K: usize = 3;

/// Maximum backward match window checked per candidate.
const MAX_NEEDLE: usize = 16;

/// Extended backward match window for high-M suffix mode.
const HIGH_M_NEEDLE_MAX: usize = 32;

/// Match length unlocking high-M proposals above default cap.
const HIGH_M_NEEDLE: usize = 8;

/// Intermediate cap while warming up high-M suffix runs.
const WARM_HIGH_CAP: usize = 32;

/// Recent occurrence slots stored per n-gram hash.
const SLOTS: usize = 4;

/// Bounded L3-resident table cap (`12.5 MiB` retained, `<= 19 MiB` peak).
const MAX_ENTRIES: usize = 262_144;

/// Runtime suffix-matching thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixCfg {
    /// Minimum matching suffix length before proposing drafts.
    pub min_len: usize,
    /// Maximum suffix draft tokens per round, zero disables.
    pub max_k: usize,
    /// Minimum cold match length to bypass GPU drafter, zero disables.
    pub bypass_min: usize,
}

impl SuffixCfg {
    /// Default minimum suffix match length.
    pub const DEFAULT_MIN: usize = 4;
    /// Default maximum suffix drafts per round.
    pub const DEFAULT_MAX: usize = 15;
    /// Default cold-start match length to bypass GPU drafting.
    pub const DEFAULT_BYPASS: usize = 6;
    /// Disabled suffix configuration.
    pub const OFF: Self = Self {
        min_len: Self::DEFAULT_MIN,
        max_k: 0,
        bypass_min: 0,
    };

    /// Whether suffix drafting is active.
    pub fn on(self) -> bool {
        self.min_len > 0 && self.max_k > 0
    }

    /// Keeps `self` when `active`, else `OFF`.
    pub fn when(self, active: bool) -> Self {
        if active { self } else { Self::OFF }
    }

    /// Reads `spec:suffix_min`, `spec:suffix_max`, and `spec:suffix_bypass`.
    pub fn from_knob(knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        Self {
            min_len: knob("spec", "suffix_min").unwrap_or(Self::DEFAULT_MIN),
            max_k: knob("spec", "suffix_max").unwrap_or(Self::DEFAULT_MAX),
            bypass_min: knob("spec", "suffix_bypass").unwrap_or(Self::DEFAULT_BYPASS),
        }
    }
}

impl Default for SuffixCfg {
    fn default() -> Self {
        Self {
            min_len: Self::DEFAULT_MIN,
            max_k: Self::DEFAULT_MAX,
            bypass_min: Self::DEFAULT_BYPASS,
        }
    }
}

/// FNV-1a 64-bit hash of trailing `len` tokens.
fn hash_tail(history: &[u32], extra: &[u32], len: usize) -> u64 {
    let total = history.len() + extra.len();
    let start = total - len;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for idx in start..total {
        let tok = if idx < history.len() {
            history[idx]
        } else {
            extra[idx - history.len()]
        };
        for b in tok.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Per-sequence n-gram index and adaptive suffix controller.
#[derive(Clone, Debug, Default)]
pub struct SuffixState {
    cfg: SuffixCfg,
    key_len: usize,
    prompt_len: usize,
    max_entries: usize,
    table: HashMap<u64, [u32; SLOTS]>,
    indexed: usize,
    k_cap: usize,
    streak: u16,
    cooldown: u16,
    misses: u16,
    mtp_k: usize,
    suf_k: usize,
    acc_ema: f32,
}

impl SuffixState {
    /// Initializes suffix tracking for `history` under `cfg`.
    ///
    /// Pass the committed prefix. Use the same prefix with appended committed
    /// tokens when proposing subsequent rounds. A separate unindexed anchor
    /// can be supplied as `tail` to the bypass and stitching methods.
    pub fn new(cfg: SuffixCfg, history: &[u32]) -> Self {
        let mut st = Self {
            cfg,
            key_len: cfg.min_len.clamp(1, 4),
            prompt_len: history.len(),
            max_entries: MAX_ENTRIES,
            k_cap: PROBE_K.min(cfg.max_k),
            acc_ema: 0.85,
            ..Self::default()
        };
        st.sync(history);
        st
    }

    /// Overrides table entry cap for bounded-memory tests.
    pub fn with_cap(mut self, cap: usize) -> Self {
        self.max_entries = cap.max(16);
        self
    }

    /// Current number of n-gram hash entries stored.
    pub fn table_len(&self) -> usize {
        self.table.len()
    }

    /// Whether the sequence is in a hot copy streak.
    pub fn is_hot(&self) -> bool {
        self.cfg.on() && self.streak >= 1 && self.cooldown == 0
    }

    /// Internal controller state `(k_cap, acc_ema, streak, cooldown)`.
    #[doc(hidden)]
    pub fn state_snapshot(&self) -> (usize, f32, u16, u16) {
        (self.k_cap, self.acc_ema, self.streak, self.cooldown)
    }

    fn push_slot(&mut self, history: &[u32], pos: usize, compact: bool) {
        let h = hash_tail(&history[..=pos], &[], self.key_len);
        let Ok(val) = u32::try_from(pos + 1) else {
            return;
        };
        if let Some(entry) = self.table.get_mut(&h) {
            entry.rotate_left(1);
            entry[SLOTS - 1] = val;
            return;
        }
        if self.table.len() >= self.max_entries {
            if !compact {
                return;
            }
            self.compact(history, pos);
        }
        let mut slot = [0u32; SLOTS];
        slot[SLOTS - 1] = val;
        self.table.insert(h, slot);
    }

    /// Deterministically compacts table to prompt prefix and recent tail.
    fn compact(&mut self, history: &[u32], up_to: usize) {
        self.table.clear();
        let start_k = self.key_len.saturating_sub(1);
        let p_end = self.prompt_len.min(up_to).min(self.max_entries / 4);
        let t_start = up_to
            .saturating_sub((self.max_entries / 4).max(16))
            .max(p_end)
            .max(start_k);
        for pos in (start_k..p_end).chain(t_start..up_to) {
            self.push_slot(history, pos, false);
        }
    }

    /// Indexes newly appended tokens in `history`.
    fn sync(&mut self, history: &[u32]) {
        if !self.cfg.on() {
            return;
        }
        if history.len() < self.indexed {
            self.table.clear();
            self.indexed = 0;
        }
        let first = self.indexed.max(self.key_len.saturating_sub(1));
        for pos in first..history.len() {
            self.push_slot(history, pos, true);
        }
        self.indexed = history.len();
    }

    /// Finds longest match length and end index.
    fn find_pos(&self, history: &[u32], extra: &[u32], min_len: usize) -> Option<(usize, usize)> {
        let nh = history.len();
        let nt = nh + extra.len();
        if nt <= min_len {
            return None;
        }
        let h = hash_tail(history, extra, self.key_len);
        let cands = self.table.get(&h)?;
        let at = |idx: usize| -> u32 {
            if idx < nh {
                history[idx]
            } else {
                extra[idx - nh]
            }
        };
        let max_needle = if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            HIGH_M_NEEDLE_MAX
        } else {
            MAX_NEEDLE
        };
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        for &raw in cands.iter().rev() {
            if raw == 0 {
                continue;
            }
            let pos = (raw - 1) as usize;
            let need = if pos < self.prompt_len {
                min_len
            } else {
                min_len + 2
            };
            if pos >= nh || pos + 1 >= nt || pos + 1 < need {
                continue;
            }
            let lim = max_needle.max(need).min(pos + 1).min(nt - 1);
            let mut matched = 0usize;
            while matched < lim && history[pos - matched] == at(nt - 1 - matched) {
                matched += 1;
            }
            if matched >= need && matched > best_len {
                best_len = matched;
                best_pos = pos;
                if best_len >= max_needle.max(need) {
                    break;
                }
            }
        }
        (best_len >= min_len).then_some((best_len, best_pos))
    }

    /// Materializes `max_out` continuation tokens starting after `best_pos`.
    fn take_cont(history: &[u32], extra: &[u32], best_pos: usize, max_out: usize) -> Vec<u32> {
        let nh = history.len();
        let nt = nh + extra.len();
        let mut out = Vec::with_capacity(max_out);
        let mut idx = best_pos + 1;
        while out.len() < max_out {
            let tok = if idx < nh {
                history[idx]
            } else if idx < nt {
                extra[idx - nh]
            } else {
                out[idx - nt]
            };
            out.push(tok);
            idx += 1;
        }
        out
    }

    /// Confidence-gated proposal cap scaling safely into high-M runs.
    fn high_m_cap(&self, matched_len: usize, room: usize, cold_bypass: bool) -> usize {
        let base = if cold_bypass {
            self.k_cap.max(self.cfg.bypass_min)
        } else {
            self.k_cap
        };
        if self.cfg.max_k <= SuffixCfg::DEFAULT_MAX {
            return base.min(self.cfg.max_k).min(room);
        }
        let gate = if !self.is_hot() {
            SuffixCfg::DEFAULT_MAX
        } else if matched_len < HIGH_M_NEEDLE && self.streak < 2 {
            WARM_HIGH_CAP
        } else {
            self.cfg.max_k
        };
        base.min(gate).min(self.cfg.max_k).min(room)
    }

    /// Optimal extra suffix drafts improving marginal tok/s.
    fn budget_extra(
        spec: &impl SuffixCost,
        base_k: usize,
        (mut e, mut s, d_ms): (f64, f64, f64),
        cap: usize,
        p: f64,
    ) -> usize {
        let (mut best_k, mut best_r) = (0usize, e / (spec.verify_ms(1 + base_k) + d_ms).max(1e-6));
        for ext in 1..=cap {
            s *= p;
            e += s;
            let r = e / (spec.verify_ms(1 + base_k + ext) + d_ms).max(1e-6);
            if r > best_r * (1.0 + 1e-9) {
                (best_r, best_k) = (r, ext);
            }
        }
        best_k
    }

    /// Optimal tail-stitch count improving marginal tok/s over `base_k`.
    fn budget_stitch(
        &self,
        spec: &impl SuffixCost,
        base_k: usize,
        lp: Option<&[f32]>,
        cap: usize,
        p: f64,
    ) -> usize {
        let (mut e, mut s) = (1.0f64, 1.0f64);
        for j in 1..=base_k {
            s *= spec.cond(j, lp.and_then(|a| a.get(j - 1).copied()));
            e += s;
        }
        Self::budget_extra(spec, base_k, (e, s, spec.draft_ms(base_k)), cap, p)
    }

    /// Mode A: proposes zero-GPU suffix drafts bypassing DFlash launch.
    pub fn peek_bypass(
        &mut self,
        history: &[u32],
        tail: &[u32],
        spec: &impl SuffixCost,
        limit: usize,
    ) -> Option<Vec<u32>> {
        self.sync(history);
        if !self.cfg.on() || self.cooldown > 0 || limit == 0 {
            return None;
        }
        let (min_len, cold_bypass, p) = if self.is_hot() {
            let p_hi = if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
                0.995
            } else {
                0.96
            };
            (
                self.cfg.min_len.max(5),
                false,
                f64::from(self.acc_ema).clamp(0.55, p_hi),
            )
        } else if self.cfg.bypass_min > 0 && self.misses == 0 {
            (
                self.cfg.min_len.max(self.cfg.bypass_min),
                true,
                f64::from(self.acc_ema).clamp(0.50, 0.85),
            )
        } else {
            return None;
        };
        if self.cfg.max_k <= SuffixCfg::DEFAULT_MAX {
            let cap = self.high_m_cap(0, limit, cold_bypass);
            let k = Self::budget_extra(spec, 0, (1.0, 1.0, 0.0), cap, p);
            if k == 0 {
                return None;
            }
            let (_, best_pos) = self.find_pos(history, tail, min_len)?;
            return Some(Self::take_cont(history, tail, best_pos, k));
        }
        let (matched_len, best_pos) = self.find_pos(history, tail, min_len)?;
        let cap = self.high_m_cap(matched_len, limit, cold_bypass);
        let k = Self::budget_extra(spec, 0, (1.0, 1.0, 0.0), cap, p);
        if k == 0 {
            return None;
        }
        Some(Self::take_cont(history, tail, best_pos, k))
    }

    /// Mode B: appends cost-gated suffix tail onto DFlash `drafts`.
    pub fn stitch(
        &mut self,
        (history, tail): (&[u32], &[u32]),
        drafts: &mut Vec<u32>,
        (spec, lp, limit): (&impl SuffixCost, Option<&[f32]>, usize),
    ) -> bool {
        self.sync(history);
        self.mtp_k = drafts.len();
        self.suf_k = 0;
        if !self.cfg.on() || drafts.is_empty() {
            return false;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return false;
        }
        let room = limit.saturating_sub(drafts.len());
        if self.k_cap == 0 || room == 0 {
            return false;
        }
        let p_hi = if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            0.995
        } else {
            0.96
        };
        let p = if self.is_hot() {
            f64::from(self.acc_ema).clamp(0.60, p_hi)
        } else {
            f64::from(self.acc_ema).clamp(0.55, 0.82)
        };
        let legacy_k = if self.cfg.max_k <= SuffixCfg::DEFAULT_MAX {
            let max_extra = self.k_cap.min(self.cfg.max_k).min(room);
            let k = self.budget_stitch(spec, drafts.len(), lp, max_extra, p);
            if k == 0 {
                return false;
            }
            Some(k)
        } else {
            None
        };
        let min_len = self.cfg.min_len + usize::from(self.misses > 0);
        let mut needle = Vec::new();
        let extra: &[u32] = if tail.is_empty() {
            drafts
        } else {
            needle.reserve(tail.len() + drafts.len());
            needle.extend_from_slice(tail);
            needle.extend_from_slice(drafts);
            &needle
        };
        let Some((matched_len, best_pos)) = self.find_pos(history, extra, min_len) else {
            return false;
        };
        let ext_k = match legacy_k {
            Some(k) => k,
            None => {
                let max_extra = self.high_m_cap(matched_len, room, false);
                self.budget_stitch(spec, drafts.len(), lp, max_extra, p)
            }
        };
        if ext_k == 0 {
            return false;
        }
        let ext = Self::take_cont(history, extra, best_pos, ext_k);
        self.suf_k = ext.len();
        drafts.extend_from_slice(&ext);
        true
    }

    /// Select a DFlash prefix and suffix against the original full draft's rate.
    pub fn stitch_hybrid(
        &mut self,
        history: &[u32],
        tail: &[u32],
        drafts: &mut Vec<u32>,
        spec: &impl SuffixCost,
        limit: usize,
    ) -> usize {
        let full = drafts.len();
        if self.cooldown > 0 || !self.cfg.on() || full == 0 {
            self.tick_cooldown();
            return full;
        }
        let p_hi = if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            0.995
        } else {
            0.96
        };
        let p = if self.is_hot() {
            f64::from(self.acc_ema).clamp(0.60, p_hi)
        } else {
            f64::from(self.acc_ema).clamp(0.55, 0.82)
        };
        let score = |base: usize, total: usize| {
            let mut expected = 1.0;
            let mut survival = 1.0;
            for j in 1..=total {
                survival *= if j <= base { spec.cond(j, None) } else { p };
                expected += survival;
            }
            expected / (spec.verify_ms(1 + total) + spec.draft_ms(full)).max(1e-6)
        };

        let mut best = (full, score(full, full), None);
        for base in (1..=full).rev() {
            let mut candidate = drafts[..base].to_vec();
            if self.stitch((history, tail), &mut candidate, (spec, None, limit))
                && candidate.len() > base
            {
                let rate = score(base, candidate.len());
                if rate > best.1 * (1.0 + 1e-9) {
                    best = (base, rate, Some(candidate));
                }
            }
        }
        if let Some(chosen) = best.2 {
            *drafts = chosen;
        }
        self.mtp_k = best.0;
        self.suf_k = drafts.len() - best.0;
        best.0
    }

    /// Proposes direct suffix drafts without mutating round counters.
    pub fn peek_direct(&mut self, history: &[u32], limit: usize) -> Option<Vec<u32>> {
        self.sync(history);
        if !self.is_hot() || limit == 0 {
            return None;
        }
        let min_len = self.cfg.min_len.max(5);
        let (matched_len, best_pos) = self.find_pos(history, &[], min_len)?;
        let cap = self.high_m_cap(matched_len, limit, false);
        if cap == 0 {
            return None;
        }
        Some(Self::take_cont(history, &[], best_pos, cap))
    }

    /// Records a committed direct suffix round of `len` drafts.
    pub fn set_direct(&mut self, len: usize) {
        self.mtp_k = 0;
        self.suf_k = len;
    }

    /// Extends MTP `drafts` with suffix tokens up to `limit`.
    pub fn extend(&mut self, history: &[u32], drafts: &mut Vec<u32>, limit: usize) -> bool {
        self.sync(history);
        self.mtp_k = drafts.len();
        self.suf_k = 0;
        if !self.cfg.on() {
            return false;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return false;
        }
        let room = limit.saturating_sub(drafts.len());
        if self.k_cap == 0 || room == 0 {
            return false;
        }
        let min_len = self.cfg.min_len + usize::from(self.misses > 0);
        let Some((matched_len, best_pos)) = self.find_pos(history, drafts, min_len) else {
            return false;
        };
        let cap = self.high_m_cap(matched_len, room, false);
        if cap == 0 {
            return false;
        }
        let ext = Self::take_cont(history, drafts, best_pos, cap);
        self.suf_k = ext.len();
        drafts.extend_from_slice(&ext);
        true
    }

    /// Trims optional suffix drafts from `drafts` before preempting.
    pub fn trim(&mut self, drafts: &mut Vec<u32>) -> bool {
        if self.suf_k == 0 {
            return false;
        }
        drafts.truncate(self.mtp_k);
        self.suf_k = 0;
        self.streak = 0;
        true
    }

    /// Returns the non-suffix drafter token count within verified `k`.
    pub fn draft_k(&self, k: usize) -> usize {
        if self.suf_k > 0 { self.mtp_k.min(k) } else { k }
    }

    /// Clears pending round counters while keeping adaptation across pause.
    pub fn reset_round(&mut self) {
        self.mtp_k = 0;
        self.suf_k = 0;
        self.streak = 0;
    }

    fn update_ema(&mut self, accepted: usize, denom: usize) {
        if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            let tested = denom.min(accepted + 1).max(1);
            let rate = accepted as f32 / tested as f32;
            let alpha = (1.0 - 0.92f32.powi(tested.min(64) as i32)).clamp(0.25, 0.95);
            self.acc_ema = ((1.0 - alpha) * self.acc_ema + alpha * rate).clamp(0.25, 0.995);
        } else {
            let rate = accepted as f32 / denom.max(1) as f32;
            self.acc_ema = (0.75 * self.acc_ema + 0.25 * rate).clamp(0.25, 0.98);
        }
    }

    fn grow_cap(&mut self, accepted: usize, sk: usize, probe: usize) {
        if self.cfg.max_k > SuffixCfg::DEFAULT_MAX {
            if accepted * 4 >= sk * 3 {
                self.k_cap = self
                    .k_cap
                    .max(accepted)
                    .saturating_mul(2)
                    .min(self.cfg.max_k);
            } else if accepted * 2 < sk {
                self.k_cap = (accepted + 4).max(probe).min(self.k_cap);
            } else {
                self.k_cap = (self.k_cap + 4).max(accepted + 4).min(self.cfg.max_k);
            }
        } else {
            self.k_cap = (self.k_cap + 4).max(accepted + 4).min(self.cfg.max_k);
        }
    }

    /// Observe a hybrid round after scheduler truncation.
    pub fn observe_hybrid(&mut self, verified: usize, accepted: usize, base: usize) {
        self.mtp_k = base.min(verified);
        self.suf_k = verified - self.mtp_k;
        self.observe(verified, accepted.min(verified));
    }

    /// Advance the cooldown on a round that does not call stitch.
    pub fn tick_cooldown(&mut self) {
        self.cooldown = self.cooldown.saturating_sub(1);
    }

    /// Updates suffix state and returns the external drafter's `(k, accepted)`.
    ///
    /// Pass the full proposal length and the accepted prefix length before
    /// committing the bonus token. The bonus token is excluded from both.
    pub fn observe(&mut self, k: usize, accepted: usize) -> (usize, usize) {
        let (mk, sk) = (self.mtp_k, self.suf_k);
        (self.mtp_k, self.suf_k) = (0, 0);
        if !self.cfg.on() || sk == 0 {
            return (k, accepted);
        }
        let probe = PROBE_K.min(self.cfg.max_k);
        if mk == 0 {
            self.update_ema(accepted, sk);
            if accepted >= 3 {
                (self.streak, self.misses) = (self.streak.saturating_add(1), 0);
                self.grow_cap(accepted, sk, probe);
            } else if accepted >= 1 {
                (self.streak, self.misses) = (0, 0);
                self.k_cap = probe.max(accepted + 2).min(self.k_cap);
            } else {
                (self.streak, self.misses, self.k_cap) = (0, self.misses.saturating_add(1), probe);
                self.cooldown = 1u16 << self.misses.saturating_sub(1).min(3);
            }
            return (0, 0);
        }
        let suf_acc = accepted.saturating_sub(mk);
        if accepted >= mk {
            self.update_ema(suf_acc, sk);
        }
        if suf_acc >= 2 {
            (self.streak, self.misses) = (self.streak.saturating_add(1), 0);
            self.grow_cap(suf_acc, sk, probe);
        } else if suf_acc == 1 {
            (self.streak, self.misses, self.k_cap) = (0, 0, probe);
        } else if accepted >= mk {
            (self.streak, self.misses, self.k_cap) = (0, self.misses.saturating_add(1), probe);
            self.cooldown = 1u16 << self.misses.min(4);
        } else {
            self.streak = 0;
        }
        let obs_k = mk.min(k);
        (obs_k, accepted.min(obs_k))
    }
}
