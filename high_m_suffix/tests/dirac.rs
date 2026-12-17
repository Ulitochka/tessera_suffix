//! CPU Dirac checks adapted from Tessera PR #2848 (MIT).

use tessera_high_m_suffix::verify::{Target, UniformStream, Weights, accept};

fn prob(p: &Weights, id: u32) -> f64 {
    let d = p.drawn(id, 0.0);
    d.held as f64 / d.total as f64
}

fn assert_chi2(label: &str, counts: &[usize], n: usize, p: &Weights) {
    let mut chi2 = 0.0f64;
    for (id, &c) in counts.iter().enumerate() {
        let pr = prob(p, id as u32);
        if pr == 0.0 {
            assert_eq!(c, 0, "{label}: nonzero count on zero-prob token {id}");
        } else {
            let exp = pr * n as f64;
            chi2 += (c as f64 - exp).powi(2) / exp;
        }
    }
    assert!(chi2 < 24.32, "{label}: chi2={chi2:.2}");
}

#[test]
fn dirac_analytical() {
    let logits = [2.2f32, 1.7, 1.2, 0.7, 0.1, -0.5, -1.2, -2.0];
    let configs = [
        ("T0.6_full", 0.6f32, 1.0f32, 0usize, 0.0f32),
        ("T1.0_full", 1.0, 1.0, 0, 0.0),
        ("T0.6_filt", 0.6, 0.92, 6, 0.02),
        ("T1.0_filt", 1.0, 0.92, 6, 0.02),
    ];
    for (name, temp, top_p, top_k, min_p) in configs {
        let p = Weights::from_logits(&logits, temp, top_p, top_k, min_p);
        // Check every vocab token plus out-of-support zero-prob token 99.
        for c in (0..logits.len() as u32).chain([99u32]) {
            let pc = prob(&p, c);
            let drawn = p.drawn(c, 0.25);
            let held_prob = drawn.held as f64 / drawn.total as f64;
            assert!(
                (held_prob - pc).abs() < 1e-15,
                "{name} c={c}: held_prob mismatch"
            );
            assert!(
                (f64::from(p.share(c)) - pc).abs() < 1e-6,
                "{name} c={c}: share mismatch"
            );
            let p_reject = (1.0 - pc).max(0.0);
            let mut tv = 0.0f64;
            let mut cdf = 0.0f64;
            for id in 0..logits.len() as u32 {
                let pi = prob(&p, id);
                let r_x = if id == c || p_reject == 0.0 {
                    0.0
                } else {
                    let rx = pi / p_reject;
                    if rx > 1e-5 {
                        let mid = (cdf + 0.5 * rx) as f32;
                        assert_eq!(p.drawn(c, mid).id, id, "{name} c={c} id={id}: redraw");
                    }
                    cdf += rx;
                    rx
                };
                let p_emit = if id == c { pc } else { p_reject * r_x };
                let diff = (p_emit - pi).abs();
                assert!(diff < 1e-12, "{name} c={c} id={id}: diff={diff}");
                tv += 0.5 * diff;
            }
            assert!(tv < 1e-12, "{name} c={c}: tv={tv}");
            if pc == 0.0 {
                assert!(!p.holds(c, 0.0));
            }
        }
    }
    // Edge case `p_target(c) == 1.0` accepts with probability one.
    let one = Weights::one(3);
    assert!(one.holds(3, 0.0));
    assert!(one.holds(3, 1.0 - 1e-7));
    assert!(!one.holds(2, 0.0));
    assert_eq!(prob(&one, 3), 1.0);
    assert_eq!(prob(&one, 2), 0.0);
    assert_eq!(
        accept(
            &[3],
            Target::Drawn(&[one.clone(), one.clone()], &[0.999_999, 0.5])
        ),
        (1, 3)
    );
    assert_eq!(
        accept(&[2], Target::Drawn(&[one.clone(), one], &[0.0, 0.5])),
        (0, 3)
    );
}

fn markov_weights(temp: f32) -> Vec<Weights> {
    let base = [2.1f32, 1.5, 1.0, 0.5, 0.0, -0.5, -1.1, -1.8];
    (0..8usize)
        .map(|prev| {
            let mut row = [0.0f32; 8];
            for (j, slot) in row.iter_mut().enumerate() {
                *slot = base[(j + 8 - (prev % 4)) % 8];
            }
            Weights::from_logits(&row, temp, 1.0, 0, 0.0)
        })
        .collect()
}

fn check_single_dirac(temp: f32, seed: u64) {
    let logits = [2.0f32, 1.5, 1.1, 0.6, 0.1, -0.4, -1.0, -1.8];
    let p = Weights::from_logits(&logits, temp, 1.0, 0, 0.0);
    let rows = [p.clone(), p.clone()];
    let n = 100_000usize;
    for &(label, draft) in &[("top", 0u32), ("low", 7u32), ("zero", 99u32)] {
        let mut rng_d = UniformStream::new(seed);
        let mut rng_h = UniformStream::new(seed ^ 0x99);
        let (mut c_drawn, mut c_held, mut c_gumbel) =
            (vec![0usize; 8], vec![0usize; 8], vec![0usize; 8]);
        for i in 0..n as u64 {
            let u0 = rng_d.unit();
            let u1 = rng_d.unit();
            let (ad, bd) = accept(&[draft], Target::Drawn(&rows, &[u0, u1]));
            c_drawn[(if ad == 1 { draft } else { bd }) as usize] += 1;

            let h0 = rng_h.unit();
            let h1 = rng_h.unit();
            let drawn = [p.drawn(draft, h1), p.drawn(0, h1)];
            let (ah, bh) = accept(&[draft], Target::Held(&drawn, &[h0, h1]));
            c_held[(if ah == 1 { draft } else { bh }) as usize] += 1;

            let (ag, bg) = accept(&[draft], Target::Gumbel(&rows, seed, i));
            let emit_g = if ag == 1 { draft } else { bg };
            assert_eq!(emit_g, p.draw_gumbel(seed, i));
            c_gumbel[emit_g as usize] += 1;
        }
        assert_chi2(&format!("drawn_T{temp}_{label}"), &c_drawn, n, &p);
        assert_chi2(&format!("held_T{temp}_{label}"), &c_held, n, &p);
        assert_chi2(&format!("gumbel_T{temp}_{label}"), &c_gumbel, n, &p);
    }
}

fn check_multi_dirac(temp: f32, m: usize, seed: u64) {
    let trans = markov_weights(temp);
    let n_tokens = 100_000usize;
    let mut rng_d = UniformStream::new(seed);
    let mut rng_h = UniformStream::new(seed ^ 0x55aa);
    let mut counts_d = [[0usize; 8]; 4];
    let mut totals_d = [0usize; 4];
    let mut counts_h = [[0usize; 8]; 4];
    let mut totals_h = [0usize; 4];
    let (mut prev_d, mut prev_h, mut prev_g) = (0u32, 0u32, 0u32);
    let (mut made_d, mut made_h, mut pos_g) = (0usize, 0usize, 0u64);

    // Deterministic high-M suffix proposal chain verified via Dirac rules.
    let propose = |anchor: u32| -> Vec<u32> {
        let mut out = Vec::with_capacity(m);
        let mut cur = anchor;
        for _ in 0..m {
            let next = (cur + 1) % 4;
            out.push(next);
            cur = next;
        }
        out
    };

    while made_d < n_tokens {
        let drafts = propose(prev_d);
        let mut rows = Vec::with_capacity(m + 1);
        let mut cur = prev_d;
        for &d in &drafts {
            rows.push(trans[cur as usize].clone());
            cur = d;
        }
        rows.push(trans[cur as usize].clone());
        let units: Vec<f32> = (0..=m).map(|_| rng_d.unit()).collect();
        let (acc, bonus) = accept(&drafts, Target::Drawn(&rows, &units));
        for tok in drafts[..acc].iter().copied().chain([bonus]) {
            let st = (prev_d % 4) as usize;
            counts_d[st][tok as usize] += 1;
            totals_d[st] += 1;
            prev_d = tok;
            made_d += 1;
            if made_d >= n_tokens {
                break;
            }
        }
    }

    while made_h < n_tokens {
        let drafts = propose(prev_h);
        let units: Vec<f32> = (0..=m).map(|_| rng_h.unit()).collect();
        let mut drawn = Vec::with_capacity(m + 1);
        let mut cur = prev_h;
        for &d in &drafts {
            drawn.push(trans[cur as usize].drawn(d, units[m]));
            cur = d;
        }
        drawn.push(trans[cur as usize].drawn(u32::MAX, units[m]));
        let (acc, bonus) = accept(&drafts, Target::Held(&drawn, &units));
        for tok in drafts[..acc].iter().copied().chain([bonus]) {
            let st = (prev_h % 4) as usize;
            counts_h[st][tok as usize] += 1;
            totals_h[st] += 1;
            prev_h = tok;
            made_h += 1;
            if made_h >= n_tokens {
                break;
            }
        }
    }

    // Exact multi-step trajectory identity under Target::Gumbel.
    while (pos_g as usize) < 4_000 {
        let drafts = propose(prev_g);
        let mut rows = Vec::with_capacity(m + 1);
        let mut cur = prev_g;
        for &d in &drafts {
            rows.push(trans[cur as usize].clone());
            cur = d;
        }
        rows.push(trans[cur as usize].clone());
        let (acc, bonus) = accept(&drafts, Target::Gumbel(&rows, seed, pos_g));
        for tok in drafts[..acc].iter().copied().chain([bonus]) {
            let want = trans[prev_g as usize].draw_gumbel(seed, pos_g);
            assert_eq!(tok, want, "gumbel M={m} T={temp} pos={pos_g}");
            prev_g = tok;
            pos_g += 1;
        }
    }

    for st in 0..4 {
        assert!(totals_d[st] > 5_000 && totals_h[st] > 5_000);
        assert_chi2(
            &format!("multi_drawn_T{temp}_M{m}_s{st}"),
            &counts_d[st],
            totals_d[st],
            &trans[st],
        );
        assert_chi2(
            &format!("multi_held_T{temp}_M{m}_s{st}"),
            &counts_h[st],
            totals_h[st],
            &trans[st],
        );
    }
}

#[test]
fn dirac_single_step() {
    check_single_dirac(0.6, 6101);
    check_single_dirac(1.0, 6202);
}

#[test]
fn dirac_markov_chains() {
    for (temp, m, seed) in [
        (0.6, 16, 7101),
        (1.0, 16, 7202),
        (0.6, 64, 8101),
        (1.0, 64, 8202),
    ] {
        check_multi_dirac(temp, m, seed);
    }
}
