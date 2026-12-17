use tessera_high_m_suffix::{CostModel, SuffixCfg, SuffixState};

#[test]
fn suffix_promotes_direct() {
    let mut hist = vec![
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 10, 20,
    ];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![30, 40];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![30, 40, 50, 60, 70]);
    assert_eq!(st.observe(5, 5), (2, 2));
    assert!(st.is_hot());
    hist.extend_from_slice(&[30, 40, 50, 60, 70, 80]);
    let direct = st.peek_direct(&hist, 15).expect("hot direct match");
    assert_eq!(direct[..5], [90, 100, 110, 120, 130]);
    st.set_direct(direct.len());
    assert_eq!(st.observe(direct.len(), 4), (0, 0));
    assert!(st.is_hot());
}

#[test]
fn suffix_backs_off() {
    let hist = vec![1, 2, 3, 4, 99, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let mut drafts = vec![3, 4];
    assert!(st.extend(&hist, &mut drafts, 15));
    assert_eq!(st.observe(drafts.len(), 2), (2, 2));
    assert!(!st.is_hot());
    let mut next = vec![3, 4];
    assert!(!st.extend(&hist, &mut next, 15));
    assert_eq!(next, vec![3, 4]);
}

#[test]
fn suffix_disabled_noop() {
    let hist = vec![1, 2, 3, 4, 5, 6, 1, 2];
    let mut st = SuffixState::new(SuffixCfg::OFF, &hist);
    let mut drafts = vec![3, 4];
    assert!(!st.extend(&hist, &mut drafts, 15));
    assert_eq!(drafts, vec![3, 4]);
    assert_eq!(st.observe(2, 2), (2, 2));
}

#[test]
fn suffix_self_stricter() {
    let mut hist = vec![99];
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 1, 2]);
    let mut short = vec![3, 4];
    assert!(!st.extend(&hist, &mut short, 15));
    hist.extend_from_slice(&[3, 4]);
    let mut long = vec![5, 6];
    assert!(st.extend(&hist, &mut long, 15));
    assert_eq!(long[2], 7);
    assert!(st.trim(&mut long));
    assert_eq!(long, vec![5, 6]);
    st.reset_round();
    assert!(!st.is_hot());
}

#[test]
fn suffix_l3_cap() {
    let prompt: Vec<u32> = (1..=60).collect();
    let mut hist = prompt.clone();
    let mut st = SuffixState::new(SuffixCfg::default(), &hist).with_cap(64);
    for t in 100..400u32 {
        hist.push(t);
    }
    let _ = st.peek_direct(&hist, 8);
    assert!(st.table_len() <= 64, "len={}", st.table_len());
    // Prompt prefix remains matchable after deterministic compaction.
    hist.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
    let spec = CostModel::dflash();
    let bypass = st
        .peek_bypass(&hist, &[], &spec, 12)
        .expect("prompt match survives compaction");
    assert_eq!(&bypass[..4], &[7, 8, 9, 10]);
}

#[test]
fn suffix_dflash_modes() {
    let mut hist: Vec<u32> = (10..30).collect();
    hist.extend_from_slice(&[10, 11, 12, 13, 14, 15]);
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    let flat_cost = CostModel {
        base_ms: 40.0,
        per_row_ms: 0.5,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    };
    let spec_flat = flat_cost;
    let bypass = st
        .peek_bypass(&hist, &[], &spec_flat, 15)
        .expect("cold strong match bypasses GPU draft");
    assert!(bypass.len() >= 6);
    assert_eq!(&bypass[..4], &[16, 17, 18, 19]);
    st.set_direct(bypass.len());
    assert_eq!(st.observe(bypass.len(), bypass.len()), (0, 0));
    assert!(st.is_hot());
    // Steep MoE verify slope prevents wasteful over-stitching.
    let steep = CostModel {
        base_ms: 10.0,
        per_row_ms: 25.0,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    };
    let spec_steep = steep;
    let mut drafts = vec![16, 17, 18, 19, 20, 21];
    assert!(!st.stitch((&hist, &[]), &mut drafts, (&spec_steep, None, 15)));
    assert_eq!(drafts.len(), 6);
    // Flat verify curve stitches past DSpark block_size=7.
    assert!(st.stitch((&hist, &[]), &mut drafts, (&spec_flat, None, 15)));
    assert!(drafts.len() > 6, "stitched len={}", drafts.len());
    assert_eq!(&drafts[6..9], &[22, 23, 24]);
    assert_eq!(st.observe(drafts.len(), drafts.len()), (6, 6));
}

fn flat_cost() -> CostModel {
    CostModel {
        base_ms: 40.0,
        per_row_ms: 0.5,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    }
}

#[test]
fn legacy_parity() {
    let spec = flat_cost();
    // Needle-tie: older 24-token match vs newer 18-token match.
    let shared: Vec<u32> = (100..118).collect();
    let mut prompt = Vec::new();
    prompt.extend(500..506u32);
    prompt.extend_from_slice(&shared);
    prompt.extend(901..921u32);
    prompt.extend(600..606u32);
    prompt.extend_from_slice(&shared);
    prompt.extend(801..821u32);
    let mut hist = prompt.clone();
    hist.extend(500..506u32);
    hist.extend_from_slice(&shared);

    // Default max_k=15 uses MAX_NEEDLE=16 and picks newer slot.
    let mut st = SuffixState::new(SuffixCfg::default(), &hist);
    assert_eq!(st.state_snapshot(), (3, 0.85, 0, 0));
    let r1 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r1, vec![801, 802, 803, 804, 805, 806]);
    // High-M mode extends window to 32 and picks older slot.
    let cfg64 = SuffixCfg {
        min_len: 4,
        max_k: 64,
        bypass_min: 6,
    };
    let mut st64 = SuffixState::new(cfg64, &hist);
    let r1_hi = st64.peek_bypass(&hist, &[], &spec, 64).unwrap();
    assert_eq!(r1_hi, vec![901, 902, 903, 904, 905, 906]);

    // Golden d9abd0323 sequence for k_cap, acc_ema, and proposals.
    st.set_direct(r1.len());
    assert_eq!(st.observe(r1.len(), r1.len()), (0, 0));
    let ema1 = 0.75f32 * 0.85 + 0.25 * 1.0;
    assert_eq!(st.state_snapshot(), (10, ema1, 1, 0));

    let r2 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r2.len(), 10);
    assert_eq!(&r2[..4], &[801, 802, 803, 804]);
    st.set_direct(r2.len());
    assert_eq!(st.observe(r2.len(), r2.len()), (0, 0));
    let ema2 = 0.75f32 * ema1 + 0.25 * 1.0;
    assert_eq!(st.state_snapshot(), (14, ema2, 2, 0));

    let r3 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r3.len(), 14);
    st.set_direct(r3.len());
    assert_eq!(st.observe(r3.len(), r3.len()), (0, 0));
    let ema3 = 0.75f32 * ema2 + 0.25 * 1.0;
    assert_eq!(st.state_snapshot(), (15, ema3, 3, 0));

    // Partial hit 3/15 uses legacy rate 0.2 and alpha 0.25.
    let r4 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r4.len(), 15);
    st.set_direct(r4.len());
    assert_eq!(st.observe(15, 3), (0, 0));
    let ema4 = 0.75f32 * ema3 + 0.25 * (3.0 / 15.0);
    assert_eq!(st.state_snapshot(), (15, ema4, 4, 0));

    // Lowered ema4 caps budget_extra at 11 instead of 15.
    let r5 = st.peek_bypass(&hist, &[], &spec, 15).unwrap();
    assert_eq!(r5.len(), 11);
    st.set_direct(r5.len());
    assert_eq!(st.observe(r5.len(), 0), (0, 0));
    let ema6 = 0.75f32 * ema4;
    assert_eq!(st.state_snapshot(), (3, ema6, 0, 1));

    // Cooldown suppresses Mode B stitch and decrements to zero.
    let mut drafts = vec![801, 802];
    assert!(!st.stitch((&hist, &[]), &mut drafts, (&spec, None, 15)));
    assert_eq!(drafts, vec![801, 802]);
    assert_eq!(st.state_snapshot(), (3, ema6, 0, 0));
}

#[test]
fn high_m_scaling() {
    let spec = flat_cost();

    // Verbatim copy ramps into 64..160 in <= 6 rounds.
    let prompt: Vec<u32> = (10..500).collect();
    for &(max_k, want_peak) in &[(64usize, 63usize), (128, 127), (160, 159)] {
        let cfg = SuffixCfg {
            min_len: 4,
            max_k,
            bypass_min: 6,
        };
        let mut hist = prompt.clone();
        hist.extend_from_slice(&prompt[..10]);
        let mut st = SuffixState::new(cfg, &hist);
        let mut peak = 0usize;
        for round in 0..6 {
            let drafts = st
                .peek_bypass(&hist, &[], &spec, max_k)
                .expect("verbatim bypass");
            if round == 0 {
                assert!(
                    drafts.len() <= SuffixCfg::DEFAULT_MAX,
                    "cold probe must stay <= 15: got {}",
                    drafts.len()
                );
            }
            peak = peak.max(drafts.len());
            st.set_direct(drafts.len());
            assert_eq!(st.observe(drafts.len(), drafts.len()), (0, 0));
            hist.extend_from_slice(&drafts);
        }
        assert!(
            peak >= want_peak,
            "max_k={max_k}: peak={peak} < want={want_peak}"
        );
    }

    // Short match (len=6 < 8) at streak=1 stays capped at <= 32.
    let cfg160 = SuffixCfg {
        min_len: 4,
        max_k: 160,
        bypass_min: 6,
    };
    let mut h_short: Vec<u32> = (10..400).collect();
    h_short.extend_from_slice(&[9999, 10, 11, 12, 13, 14, 15]);
    let mut st_short = SuffixState::new(cfg160, &h_short);
    let r0 = st_short.peek_bypass(&h_short, &[], &spec, 160).unwrap();
    assert!(r0.len() <= SuffixCfg::DEFAULT_MAX);
    st_short.set_direct(r0.len());
    st_short.observe(r0.len(), r0.len());
    // Break followed by six matching tokens at streak one.
    h_short.extend_from_slice(&[8888, 100, 101, 102, 103, 104, 105]);
    let r1 = st_short.peek_bypass(&h_short, &[], &spec, 160).unwrap();
    assert!(r1.len() <= 32, "short streak=1 cap violated: {}", r1.len());

    // Steep MoE curve blocks suffix drafts at max_k=160.
    let steep = CostModel {
        base_ms: 10.0,
        per_row_ms: 25.0,
        draft_round_ms: 6.0,
        draft_each_ms: 0.0,
    };
    assert!(st_short.peek_bypass(&h_short, &[], &steep, 160).is_none());
    let mut drafts = vec![106, 107, 108, 109];
    assert!(!st_short.stitch((&h_short, &[]), &mut drafts, (&steep, None, 160)));

    // Partial hit (16/96) adapts cap downward instead of blindly growing.
    let mut h_part: Vec<u32> = (10..500).collect();
    h_part.extend_from_within(..10);
    let mut st_part = SuffixState::new(cfg160, &h_part);
    for _ in 0..4 {
        let d = st_part.peek_bypass(&h_part, &[], &spec, 160).unwrap();
        st_part.set_direct(d.len());
        st_part.observe(d.len(), d.len());
        h_part.extend_from_slice(&d);
    }
    let big = st_part.peek_bypass(&h_part, &[], &spec, 160).unwrap();
    assert!(big.len() >= 48, "big={}", big.len());
    st_part.set_direct(big.len());
    st_part.observe(big.len(), 16);
    h_part.extend_from_slice(&big[..16]);
    let adapted = st_part.peek_bypass(&h_part, &[], &spec, 160).unwrap();
    assert!(
        adapted.len() <= 32,
        "partial hit must adapt down: {}",
        adapted.len()
    );

    // Cold synthesis: zero proposals on unique tokens and miss reset.
    let mut cold_hist: Vec<u32> = (1000..1120).collect();
    let mut st_cold = SuffixState::new(cfg160, &cold_hist);
    for tok in 1120..1220u32 {
        cold_hist.push(tok);
        assert!(st_cold.peek_bypass(&cold_hist, &[], &spec, 160).is_none());
        let mut d = vec![tok + 1000, tok + 1001];
        assert!(!st_cold.stitch((&cold_hist, &[]), &mut d, (&spec, None, 160)));
    }
    // False-positive match stays <= 15 and cools down on miss.
    cold_hist.extend_from_slice(&[1000, 1001, 1002, 1003, 1004, 1005]);
    let fp = st_cold
        .peek_bypass(&cold_hist, &[], &spec, 160)
        .expect("cold bypass probe");
    assert!(fp.len() <= SuffixCfg::DEFAULT_MAX);
    st_cold.set_direct(fp.len());
    assert_eq!(st_cold.observe(fp.len(), 0), (0, 0));
    assert!(!st_cold.is_hot());
    assert!(st_cold.peek_bypass(&cold_hist, &[], &spec, 160).is_none());

    // Default config remains capped at 15.
    assert_eq!(SuffixCfg::default().max_k, 15);
}
