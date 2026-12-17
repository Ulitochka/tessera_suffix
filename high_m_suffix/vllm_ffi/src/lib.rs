//! C ABI for vLLM's scheduler-side suffix drafter.

use std::slice;
use tessera_high_m_suffix::{CostModel, SuffixCfg, SuffixState};

pub struct Request {
    history: Vec<u32>,
    suffix: SuffixState,
}

/// # Safety
/// `prompt` must point to `len` readable IDs when `len` is nonzero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tessera_suffix_new(
    prompt: *const u32,
    len: usize,
    max_k: usize,
) -> *mut Request {
    let history = if len == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(prompt, len) }.to_vec()
    };
    let suffix = SuffixState::new(
        SuffixCfg {
            max_k,
            ..SuffixCfg::default()
        },
        &history,
    );
    Box::into_raw(Box::new(Request { history, suffix }))
}

/// Feed committed tokens and actual verification counts, then propose up to
/// `limit` IDs.
///
/// # Safety
/// `request` must be a live, exclusively accessed handle. `committed` and
/// `out` must cover `len` readable and `limit` writable IDs respectively
/// when their lengths are nonzero, and must not alias request storage.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tessera_suffix_step(
    request: *mut Request,
    committed: *const u32,
    len: usize,
    verified: usize,
    accepted: usize,
    out: *mut u32,
    limit: usize,
) -> usize {
    let request = unsafe { &mut *request };
    if verified > 0 {
        request.suffix.set_direct(verified);
        request.suffix.observe(verified, accepted);
    }
    if len > 0 {
        request
            .history
            .extend_from_slice(unsafe { slice::from_raw_parts(committed, len) });
    }
    if limit == 0 {
        return 0;
    }
    let mut draft = Vec::new();
    request.suffix.extend(&request.history, &mut draft, limit);
    if !draft.is_empty() {
        unsafe { slice::from_raw_parts_mut(out, draft.len()) }.copy_from_slice(&draft);
    }
    draft.len()
}

/// # Safety
/// `request` must be a live handle returned by `tessera_suffix_new` and must
/// not be used after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tessera_suffix_free(request: *mut Request) {
    drop(unsafe { Box::from_raw(request) });
}

/// # Safety
/// Same pointer and ownership requirements as tessera_suffix_new.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tessera_hybrid_new(
    prompt: *const u32,
    len: usize,
    max_k: usize,
    min_len: usize,
    bypass_min: usize,
) -> *mut Request {
    let history = unsafe { slice::from_raw_parts(prompt, len) }.to_vec();
    let suffix = SuffixState::new(
        SuffixCfg {
            max_k,
            min_len,
            bypass_min,
        },
        &history,
    );
    Box::into_raw(Box::new(Request { history, suffix }))
}

/// Feed actual verification and propose a bypass against the new anchor.
/// # Safety
/// Live exclusive request; readable committed and writable out buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tessera_hybrid_begin(
    request: *mut Request,
    committed: *const u32,
    len: usize,
    verified: usize,
    accepted: usize,
    base: usize,
    stitch_enabled: bool,
    out: *mut u32,
    limit: usize,
) -> usize {
    let request = unsafe { &mut *request };
    request.suffix.observe_hybrid(verified, accepted, base);
    if len == 0 {
        return 0;
    }
    request
        .history
        .extend_from_slice(unsafe { slice::from_raw_parts(committed, len) });
    let (anchor, history) = request.history.split_last().unwrap();
    let Some(draft) = request.suffix.peek_bypass(
        history,
        slice::from_ref(anchor),
        &CostModel::dflash(),
        limit,
    ) else {
        if !stitch_enabled {
            request.suffix.tick_cooldown();
        }
        return 0;
    };
    request.suffix.set_direct(draft.len());
    unsafe { slice::from_raw_parts_mut(out, draft.len()) }.copy_from_slice(&draft);
    draft.len()
}

/// # Safety
/// Live exclusive request; out contains base initialized IDs and limit writable IDs.
/// chosen_base must point to one writable size, distinct from out and request.
/// A nonempty committed history must have been supplied before proposing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tessera_hybrid_stitch(
    request: *mut Request,
    out: *mut u32,
    base: usize,
    limit: usize,
    chosen_base: *mut usize,
) -> usize {
    let request = unsafe { &mut *request };
    let chosen_base = unsafe { &mut *chosen_base };
    *chosen_base = base;
    let Some((anchor, history)) = request.history.split_last() else {
        return base;
    };
    let out = unsafe { slice::from_raw_parts_mut(out, limit) };
    let mut draft = out[..base].to_vec();
    *chosen_base = request.suffix.stitch_hybrid(
        history,
        slice::from_ref(anchor),
        &mut draft,
        &CostModel::dflash(),
        limit,
    );
    out[..draft.len()].copy_from_slice(&draft);
    draft.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_uses_the_anchor_once_and_reports_the_selected_base() {
        let mut prompt: Vec<u32> = (10..30).collect();
        prompt.extend([10, 11, 12, 13, 14]);
        let anchor = [15];
        let mut out = [0; 16];
        unsafe {
            let request = tessera_hybrid_new(prompt.as_ptr(), prompt.len(), 16, 4, 6);
            let size = tessera_hybrid_begin(
                request,
                anchor.as_ptr(),
                1,
                0,
                0,
                0,
                true,
                out.as_mut_ptr(),
                out.len(),
            );
            assert!(size > 0);
            assert_eq!(out[0], 16);
            tessera_suffix_free(request);

            let request = tessera_hybrid_new(prompt.as_ptr(), prompt.len(), 16, 4, 6);
            tessera_hybrid_begin(
                request,
                anchor.as_ptr(),
                1,
                0,
                0,
                0,
                true,
                out.as_mut_ptr(),
                0,
            );
            out[..15].fill(900);

            out[..2].copy_from_slice(&[16, 17]);
            let mut base = 0;
            let size = tessera_hybrid_stitch(request, out.as_mut_ptr(), 15, out.len(), &mut base);
            assert_eq!(base, 1);
            assert!(size > 2);
            assert_eq!(&out[..3], &[16, 17, 18]);
            // The scheduler verified only the base, so no suffix rejection occurred.
            let next = [16, 17];
            let size = tessera_hybrid_begin(
                request,
                next.as_ptr(),
                2,
                base,
                base,
                base,
                true,
                out.as_mut_ptr(),
                out.len(),
            );
            assert!(size > 0);
            assert_eq!(out[0], 18);
            tessera_suffix_free(request);
        }
    }
}
