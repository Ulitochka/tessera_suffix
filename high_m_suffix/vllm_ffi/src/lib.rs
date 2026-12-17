//! C ABI for vLLM's scheduler-side suffix drafter.

use std::slice;
use tessera_high_m_suffix::{SuffixCfg, SuffixState};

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
