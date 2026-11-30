//! Test-only coordination for stale Present admission after packet validation.

use crate::backend::Dx12SurfaceImage;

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
