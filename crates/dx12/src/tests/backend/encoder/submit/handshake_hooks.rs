//! Scoped test-only injection around DX12 submission handoff boundaries.
//!
//! Hooks are thread-local because a test's submission and its callback must
//! share a worker thread. Their guards clear skipped injections during unwind
//! so another test cannot inherit a stale failure path.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PostNativeHandoff {
    QueueWait,
    QueueSignal,
    SegmentedBoundary,
    Present,
}

thread_local! {
    static POST_NATIVE_HANDOFF: std::cell::Cell<Option<PostNativeHandoff>> = const {
        std::cell::Cell::new(None)
    };
    static PRE_ADMISSION: std::cell::RefCell<Option<Box<dyn FnMut(&api::BoundStep<Dx12>)>>> = const {
        std::cell::RefCell::new(None)
    };
}

pub(super) struct PostNativeHandoffGuard(PostNativeHandoff);

impl Drop for PostNativeHandoffGuard {
    fn drop(&mut self) {
        POST_NATIVE_HANDOFF.with(|slot| {
            if slot.get() == Some(self.0) {
                slot.set(None);
            }
        });
    }
}

pub(super) struct PreAdmissionGuard;

impl Drop for PreAdmissionGuard {
    fn drop(&mut self) {
        PRE_ADMISSION.with(|hook| hook.borrow_mut().take());
    }
}

pub(super) fn inject_post_native_handoff(handoff: PostNativeHandoff) -> PostNativeHandoffGuard {
    POST_NATIVE_HANDOFF.with(|slot| {
        assert!(
            slot.replace(Some(handoff)).is_none(),
            "handoff injection already armed"
        );
    });
    PostNativeHandoffGuard(handoff)
}

pub(super) fn inject_pre_admission(
    hook: impl FnMut(&api::BoundStep<Dx12>) + 'static,
) -> PreAdmissionGuard {
    PRE_ADMISSION.with(|slot| {
        assert!(
            slot.borrow_mut().replace(Box::new(hook)).is_none(),
            "admission injection already armed"
        );
    });
    PreAdmissionGuard
}

pub(super) fn pre_admission(step: &api::BoundStep<Dx12>) {
    PRE_ADMISSION.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook(step);
        }
    });
}

pub(super) fn post_native_handoff(handoff: PostNativeHandoff) -> Result<(), Error> {
    let injected = POST_NATIVE_HANDOFF.with(|slot| {
        if slot.get() == Some(handoff) {
            slot.set(None);
            true
        } else {
            false
        }
    });
    if injected {
        let operation = match handoff {
            PostNativeHandoff::QueueWait => "Queue::Wait",
            PostNativeHandoff::QueueSignal => "Queue::Signal",
            PostNativeHandoff::SegmentedBoundary => "segmented queue boundary",
            PostNativeHandoff::Present => "Present",
        };
        return Err(Error::Backend(format!(
            "injected post-native {operation} failure"
        )));
    }
    Ok(())
}
