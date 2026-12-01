//! Publication state shared by immutable index copies and packed TLAS inputs.

use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

const PENDING: u8 = 0;
const ACCEPTED: u8 = 1;
const INVALID: u8 = 2;

/// Identity and publication state for one immutable prepared GPU input.
///
/// The token retains its allocation identity through build preflight and the
/// accepted build signature. The native buffer has separate ownership.
#[derive(Clone)]
pub(crate) struct PreparedInputId(Arc<AtomicU8>);

impl PreparedInputId {
    pub(super) fn new() -> Self {
        Self(Arc::new(AtomicU8::new(PENDING)))
    }

    pub(super) fn key(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    pub(super) fn is_pending(&self) -> bool {
        self.0.load(Ordering::Acquire) == PENDING
    }

    pub(super) fn is_accepted(&self) -> bool {
        self.0.load(Ordering::Acquire) == ACCEPTED
    }

    pub(super) fn accept(&self) {
        let previous =
            self.0
                .compare_exchange(PENDING, ACCEPTED, Ordering::AcqRel, Ordering::Acquire);
        debug_assert!(
            previous.is_ok(),
            "prepared input initialization was preflighted"
        );
    }

    pub(super) fn invalidate(&self) {
        self.0.store(INVALID, Ordering::Release);
    }
}

impl PartialEq for PreparedInputId {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for PreparedInputId {}
