//! Tessera's token acceptance for already-prepared rows (MIT).

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drawn {
    pub total: u64,
    pub held: u64,
    pub id: u32,
}

impl Drawn {
    pub const fn new(id: u32, total: u64, held: u64) -> Self {
        Self { total, held, id }
    }
}

/// The step of the uniform stream's state.
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// SplitMix uniform stream used by the upstream Dirac tests.
#[derive(Clone, Copy, Debug)]
pub struct UniformStream(u64);

impl UniformStream {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(GOLDEN);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }
}

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;

/// Deterministic 10-round Philox4x32 counter-based PRNG block.
fn philox4x32(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = u64::from(PHILOX_M0) * u64::from(ctr[0]);
        let p1 = u64::from(PHILOX_M1) * u64::from(ctr[2]);
        ctr = [
            ((p1 >> 32) as u32) ^ ctr[1] ^ key[0],
            p1 as u32,
            ((p0 >> 32) as u32) ^ ctr[3] ^ key[1],
            p0 as u32,
        ];
        key[0] = key[0].wrapping_add(PHILOX_W0);
        key[1] = key[1].wrapping_add(PHILOX_W1);
    }
    ctr
}

/// Converts 52-bit integer `bits` to open-interval uniform in `(0, 1)`.
fn bits_to_uniform(bits: u64) -> f64 {
    ((bits & ((1u64 << 52) - 1)) as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

/// Stateless open-interval uniform in `(0, 1)` for `(seed, pos, id)`.
pub fn uniform(seed: u64, pos: u64, id: u32) -> f64 {
    let ctr = [id, pos as u32, (pos >> 32) as u32, 0];
    let key = [seed as u32, (seed >> 32) as u32];
    let out = philox4x32(ctr, key);
    bits_to_uniform((u64::from(out[0]) << 20) ^ (u64::from(out[1]) >> 12))
}

/// Exact i.i.d. `Gumbel(0, 1)` variate for `(seed, pos, id)`.
pub fn noise(seed: u64, pos: u64, id: u32) -> f64 {
    -(-uniform(seed, pos, id).ln()).ln()
}

/// Exact Gumbel-Max draw over filtered `(id, weight)` candidates.
pub(crate) fn draw_cands(cands: &[(u32, f32)], scale: f32, seed: u64, pos: u64) -> u32 {
    if cands.is_empty() {
        return 0;
    }
    if cands.len() == 1 {
        return cands[0].0;
    }
    let mut best_id = cands[0].0;
    let mut best_score = f64::NEG_INFINITY;
    let mut found = false;
    for &(id, w) in cands {
        let q = fixed(w, scale);
        if q == 0 {
            continue;
        }
        let score = (q as f64).ln() + noise(seed, pos, id);
        if !found || score > best_score || (score == best_score && id < best_id) {
            best_score = score;
            best_id = id;
            found = true;
        }
    }
    best_id
}

/// The fixed-point weight at `unit` of `total`, rounded down.
fn goal(unit: f32, total: u64) -> u64 {
    let target = (f64::from(unit) * total as f64).floor() as u64;
    target.min(total.saturating_sub(1))
}

/// One row's kept ids in id order, and their weights.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Weights {
    pub(crate) cands: Vec<(u32, f32)>,
    /// Draws sum weights in fixed point, by this unit.
    pub(crate) scale: f32,
    total: u64,
}

impl Weights {
    /// All the weight on `id`.
    pub fn one(id: u32) -> Self {
        Self::new(vec![(id, 1.0)], 1.0)
    }

    /// `cands` put in id order, summed in fixed point.
    fn new(mut cands: Vec<(u32, f32)>, scale: f32) -> Self {
        if !cands.is_sorted_by_key(|c| c.0) {
            cands.sort_unstable_by_key(|c| c.0);
        }
        Self::ordered(cands, scale)
    }

    /// `cands`, already in id order, summed in fixed point.
    fn ordered(cands: Vec<(u32, f32)>, scale: f32) -> Self {
        debug_assert!(cands.is_sorted_by_key(|c| c.0));
        let total = cands.iter().map(|c| fixed(c.1, scale)).sum();
        Self {
            cands,
            scale,
            total,
        }
    }

    /// The share of the weight on `id`.
    pub fn share(&self, id: u32) -> f32 {
        let on = self.cands.iter().filter(|c| c.0 == id);
        let on: u64 = on.map(|c| fixed(c.1, self.scale)).sum();
        (on as f64 / self.total as f64) as f32
    }

    /// The fixed-point weight at `unit`, rounded down.
    fn target(&self, unit: f32) -> u64 {
        goal(unit, self.total)
    }

    /// The device verify answer: redraw at `unit` without `draft`.
    pub fn drawn(&self, draft: u32, unit: f32) -> Drawn {
        let on = self.cands.iter().filter(|c| c.0 == draft);
        let held = on.map(|c| fixed(c.1, self.scale)).sum();
        Drawn::new(self.redraw(draft, unit), self.total, held)
    }

    /// Whether `unit` falls within `id`'s weight.
    pub fn holds(&self, id: u32, unit: f32) -> bool {
        let on = self.cands.iter().filter(|c| c.0 == id);
        self.target(unit) < on.map(|c| fixed(c.1, self.scale)).sum::<u64>()
    }

    /// Permutation-invariant Gumbel-Max draw for `(seed, pos)`.
    pub fn draw_gumbel(&self, seed: u64, pos: u64) -> u32 {
        draw_cands(&self.cands, self.scale, seed, pos)
    }

    /// The id at `unit` of the weight, walking ids upward.
    pub fn draw(&self, unit: f32) -> u32 {
        let target = self.target(unit);
        let mut acc = 0u64;
        for &(id, w) in &self.cands {
            acc += fixed(w, self.scale);
            if target < acc {
                return id;
            }
        }
        self.cands.last().map_or(0, |c| c.0)
    }

    /// As `draw`, over the ids other than `id`.
    fn redraw(&self, id: u32, unit: f32) -> u32 {
        let rest = self.cands.iter().filter(|c| c.0 != id);
        let rest = Self::ordered(rest.copied().collect(), self.scale);
        match rest.total > 0 {
            true => rest.draw(unit),
            false => self.draw(unit),
        }
    }
}

/// `e^x` in the device sampler's own unfused F32 steps.
pub(crate) fn exp_f32(x: f32) -> f32 {
    // Cephes `expf`. Clamping keeps `2^n` normal.
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = (x - n * 0.693_359_4) - n * -2.121_944_4e-4;
    let mut y = 1.987_569_1e-4_f32;
    for c in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        0.166_666_66,
        0.5,
    ] {
        y = y * r + c;
    }
    let y = (y * (r * r) + r) + 1.0;
    y * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// A candidate's weight, `e^((v - max) / temp)`.
pub(crate) fn weight(v: f32, max: f32, temp: f32) -> f32 {
    if v == max || temp.is_infinite() {
        return 1.0;
    }
    exp_f32((v - max) / temp)
}

/// The fixed-point unit: `width` weights of one fit 63 bits.
pub(crate) fn fixed_scale(width: usize) -> f32 {
    let bits = usize::BITS - width.leading_zeros();
    2f32.powi(63 - bits as i32)
}

/// A weight of at most one in fixed point.
pub(crate) fn fixed(w: f32, scale: f32) -> u64 {
    (w * scale) as u64
}

/// The target's answer after each verify row.
#[derive(Clone, Copy, Debug)]
pub enum Target<'a> {
    /// The likeliest id after each row.
    Ids(&'a [u32]),
    /// Each row's weights, and one uniform for each row.
    Drawn(&'a [Weights], &'a [f32]),
    /// Each row's device verify answer, and one uniform a row.
    Held(&'a [Drawn], &'a [f32]),
    /// Each row's weights, Philox seed, and starting token position.
    Gumbel(&'a [Weights], u64, u64),
}

/// The count of held drafts, and the next token.
pub fn accept(drafts: &[u32], target: Target) -> (usize, u32) {
    // Zero drafts is a plain pick.
    let n = drafts.len();
    match target {
        Target::Ids(ids) => {
            assert_eq!(ids.len(), n + 1);
            let held = drafts.iter().zip(ids).take_while(|(d, i)| d == i).count();
            (held, ids[held])
        }
        Target::Drawn(rows, units) => {
            assert_eq!((rows.len(), units.len()), (n + 1, n + 1));
            for (i, &draft) in drafts.iter().enumerate() {
                if !rows[i].holds(draft, units[i]) {
                    return (i, rows[i].redraw(draft, units[n]));
                }
            }
            (n, rows[n].draw(units[n]))
        }
        Target::Held(rows, units) => {
            assert_eq!((rows.len(), units.len()), (n + 1, n + 1));
            let held = |&(r, &u): &(&Drawn, &f32)| goal(u, r.total) < r.held;
            let n = rows.iter().zip(units).take(n).take_while(held).count();
            (n, rows[n].id)
        }
        Target::Gumbel(rows, seed, start_pos) => {
            assert_eq!(rows.len(), n + 1);
            for (i, &draft) in drafts.iter().enumerate() {
                let pick = rows[i].draw_gumbel(seed, start_pos.wrapping_add(i as u64));
                if pick != draft {
                    return (i, pick);
                }
            }
            let p = start_pos.wrapping_add(n as u64);
            (n, rows[n].draw_gumbel(seed, p))
        }
    }
}

/// Orders candidates by descending logit, then ascending id.
fn by_logit(a: &(u32, f32), b: &(u32, f32)) -> Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

/// Top-k, then top-p by `fix`'s weights, keeping id order.
pub(crate) fn filter_top(
    cands: &mut Vec<(u32, f32)>,
    top_k: usize,
    top_p: f32,
    fix: impl Fn(f32) -> u64,
) {
    let parted = top_k > 0 && cands.len() > top_k;
    if parted {
        cands.select_nth_unstable_by(top_k - 1, by_logit);
        cands.truncate(top_k);
    }
    if top_p < 1.0 && cands.len() > 1 {
        let mut ranked = cands.clone();
        ranked.sort_unstable_by(by_logit);
        let fixed: Vec<u64> = ranked.iter().map(|&(_, v)| fix(v)).collect();
        let total: u64 = fixed.iter().sum();
        let limit = (f64::from(top_p) * total as f64).ceil() as u64;
        let mut acc = 0u64;
        let mut keep = ranked.len();
        for (i, &q) in fixed.iter().enumerate() {
            acc += q;
            if acc >= limit {
                keep = i + 1;
                break;
            }
        }
        // The last kept candidate bounds the set.
        let edge = ranked[keep.max(1) - 1];
        cands.retain(|c| by_logit(c, &edge).is_le());
    }
    if parted {
        cands.sort_unstable_by_key(|c| c.0);
    }
}

impl Weights {
    /// Converts a logits row using Tessera's temperature and top-k/p filters.
    ///
    /// Supply logits after applying any request-specific masks or edits.
    pub fn from_logits(logits: &[f32], temp: f32, top_p: f32, top_k: usize, min_p: f32) -> Self {
        let mut max = f32::NEG_INFINITY;
        let mut best = 0;
        for (id, &value) in logits.iter().enumerate() {
            if value.is_finite() && value > max {
                max = value;
                best = id as u32;
            }
        }
        if temp <= 0.0 || !max.is_finite() {
            return Self::one(best);
        }
        let mut floor = max - 20.0 * temp;
        if min_p > 0.0 {
            floor = floor.max(max + temp * min_p.ln());
        }
        let mut candidates: Vec<_> = logits
            .iter()
            .enumerate()
            .filter(|&(_, &value)| value.is_finite() && value >= floor)
            .map(|(id, &value)| (id as u32, value))
            .collect();
        if candidates.is_empty() {
            return Self::one(best);
        }
        let scale = fixed_scale(logits.len());
        filter_top(&mut candidates, top_k, top_p, |v| {
            fixed(weight(v, max, temp), scale)
        });
        for candidate in &mut candidates {
            candidate.1 = weight(candidate.1, max, temp);
        }
        Self::ordered(candidates, scale)
    }
}
