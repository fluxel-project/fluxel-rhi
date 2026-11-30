//! Test-only injection points for native-fence retirement failure handling.

use std::cell::Cell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FailureStage {
    Event,
    Wait,
    SetEvent,
}

thread_local! {
    static FAILURE_STAGE: Cell<Option<FailureStage>> = const { Cell::new(None) };
    static DIRECT_SIGNAL_COUNTDOWN: Cell<Option<u8>> = const { Cell::new(None) };
}

#[cfg(test)]
pub(super) fn fail_direct_signal(ordinal: u32) -> bool {
    ordinal == 0
        && DIRECT_SIGNAL_COUNTDOWN.with(|slot| match slot.get() {
            Some(1) => {
                slot.set(None);
                true
            }
            Some(remaining) => {
                slot.set(Some(remaining - 1));
                false
            }
            None => false,
        })
}

pub(super) fn fail_here(stage: FailureStage) -> bool {
    FAILURE_STAGE.with(|slot| {
        if slot.get() == Some(stage) {
            slot.set(None);
            true
        } else {
            false
        }
    })
}

#[cfg(feature = "hardware-tests")]
pub(super) fn inject_failure(stage: FailureStage) {
    FAILURE_STAGE.with(|slot| slot.set(Some(stage)));
}

#[cfg(feature = "hardware-tests")]
pub(super) fn registration_failure_is_armed() -> bool {
    FAILURE_STAGE.with(|slot| slot.get().is_some())
}

#[cfg(feature = "hardware-tests")]
pub(super) fn inject_direct_signal_failure_after(signals: u8) {
    DIRECT_SIGNAL_COUNTDOWN.with(|slot| slot.set(Some(signals)));
}
