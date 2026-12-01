//! Test-only coordination for stale Present admission after packet validation.

use crate::backend::Dx12SurfaceImage;

#[cfg(feature = "hardware-tests")]
thread_local! {
    static FAIL_NEXT_PRESENT1: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Scoped one-shot failure at the native `Present1` call boundary.
///
/// This is intentionally narrower than submission's post-handoff injection:
/// no DXGI call is made, so the surface's ordinary failed-Present path can be
/// observed deterministically without claiming an uncertain native handoff.
#[cfg(feature = "hardware-tests")]
pub(crate) struct Present1FailureGuard;

#[cfg(feature = "hardware-tests")]
impl Drop for Present1FailureGuard {
    fn drop(&mut self) {
        FAIL_NEXT_PRESENT1.with(|armed| armed.set(false));
    }
}

#[cfg(feature = "hardware-tests")]
pub(crate) fn fail_next_present1() -> Present1FailureGuard {
    FAIL_NEXT_PRESENT1.with(|armed| {
        assert!(
            !armed.replace(true),
            "Present1 failure injection already armed"
        );
    });
    Present1FailureGuard
}

#[cfg(feature = "hardware-tests")]
pub(crate) fn take_present1_failure() -> bool {
    FAIL_NEXT_PRESENT1.with(|armed| armed.replace(false))
}

/// Invalidates a live lease without presenting it.
///
/// The submit fixture invokes this only after Core packet validation has
/// accepted the binding. It models a native generation change between that
/// validation boundary and backend handoff; no DXGI call or GPU work occurs.
pub(crate) fn invalidate_for_submit(image: &Dx12SurfaceImage) {
    let mut inner = image
        .0
        .state
        .inner
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    inner.generation = inner.generation.wrapping_add(1);
    inner.acquired = false;
    inner.full_presented = false;
}
