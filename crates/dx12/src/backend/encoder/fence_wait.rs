//! A native fence event wakes the executor without blocking its polling thread.

use std::{
    ffi::c_void,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use fluxel_rhi_core::api::Error;
use windows::Win32::{
    Foundation::{CloseHandle, FILETIME, HANDLE, WAIT_TIMEOUT},
    Graphics::Direct3D12::ID3D12Fence,
    System::Threading::{
        CloseThreadpoolWait, CreateEventW, CreateThreadpoolWait,
        DisassociateCurrentThreadFromCallback, PTP_CALLBACK_INSTANCE, PTP_WAIT, SetThreadpoolWait,
        WaitForThreadpoolWaitCallbacks,
    },
};

use super::{Dx12Device, native_error, submit::retire};

pub(in crate::backend) fn fence_progress(completed: u64, target: u64) -> Result<bool, Error> {
    if completed == u64::MAX {
        Err(Error::DeviceLost)
    } else {
        Ok(completed >= target)
    }
}

struct WakeState {
    wait_result: AtomicU32,
    waker: Mutex<Option<Waker>>,
}

const WAIT_PENDING: u32 = u32::MAX;

unsafe extern "system" fn wake_on_fence(
    callback: PTP_CALLBACK_INSTANCE,
    context: *mut c_void,
    _: PTP_WAIT,
    wait_result: u32,
) {
    // The registration owns this Arc reference until callbacks have drained.
    let waker = {
        // SAFETY: `Registration` converts its owning Arc into this exact raw
        // pointer and drains every thread-pool callback before recovering it.
        // Therefore this callback observes a live WakeState for its duration.
        let state = unsafe { &*(context.cast::<WakeState>()) };
        state.wait_result.store(wait_result, Ordering::Release);
        state.waker.lock().unwrap_or_else(|p| p.into_inner()).take()
    };
    // Waker::wake may synchronously finish and drop this future. Release the
    // waiter's cleanup gate before invoking user executor code; no context is
    // accessed after this point.
    // SAFETY: this is the thread-pool callback instance supplied by Windows;
    // disassociating it before wake prevents Drop from deadlocking on itself.
    unsafe { DisassociateCurrentThreadFromCallback(callback) };
    if let Some(waker) = waker {
        waker.wake();
    }
}

struct Registration {
    wait: PTP_WAIT,
    event: Option<HANDLE>,
    context: *const WakeState,
    state: Arc<WakeState>,
}

impl Drop for Registration {
    fn drop(&mut self) {
        // SAFETY: this Registration exclusively owns `wait`, its event, and
        // the Arc raw pointer. Cancelling and draining callbacks first proves
        // no callback can read `context` before it is converted back to Arc.
        unsafe {
            SetThreadpoolWait(self.wait, None, None);
            WaitForThreadpoolWaitCallbacks(self.wait, true);
            CloseThreadpoolWait(self.wait);
            drop(Arc::from_raw(self.context));
            if let Some(event) = self.event.take() {
                let _ = CloseHandle(event);
            }
        }
    }
}

// D3D12 has no API to cancel a SetEventOnCompletion registration. A dropped
// future transfers its event to the device until the fence reaches the target.
pub(crate) struct AbandonedFenceEvent {
    pub(super) value: u64,
    pub(super) fence: ID3D12Fence,
    event: Option<HANDLE>,
    // Only uncertain native work uses this. Its submission has already
    // reached D3D12, so losing every public Device must not release native
    // owners without completion evidence.
    owner: Option<Dx12Device>,
    // Residency registration can fail after native acceptance. Keep its
    // native allocation owner alongside the fence on that error-only path.
    _pageable: Option<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>,
}

#[cfg(all(test, feature = "hardware-tests"))]
impl AbandonedFenceEvent {
    pub(super) fn retains_pageable(&self) -> bool {
        self._pageable.is_some()
    }
}

// A HANDLE is an OS value; this type only transfers and closes it. It never
// dereferences the handle from another thread.
// SAFETY: the event HANDLE is transferred as an owned OS value. No thread
// dereferences it, and retirement closes it only after fence observation.
unsafe impl Send for AbandonedFenceEvent {}

impl Drop for AbandonedFenceEvent {
    fn drop(&mut self) {
        // SAFETY: this type owns the event HANDLE after the future transfers
        // it; retirement only drops it once its fence can no longer signal it.
        if let Some(event) = self.event.take() {
            // SAFETY: this entry owns the transferred event HANDLE.
            unsafe {
                let _ = CloseHandle(event);
            }
        }
    }
}

impl AbandonedFenceEvent {
    pub(super) fn retain_after(&self, completed: u64) -> bool {
        // On device loss, retain any owner of uncertain issued work because
        // the sentinel supplies no completion proof. Ordinary cancelled
        // futures carry no owner and may release their event on loss.
        (completed == u64::MAX && self.owner.is_some())
            || (completed != u64::MAX && self.value > completed)
    }
}

/// Transfers a cancelled future's event to ordinary fence-only retirement.
///
/// This path deliberately keeps no extra device Arc; failed autonomous
/// retirement registration uses the separate quarantine helper below.
pub(super) fn retain_abandoned_event(
    device: &Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    event: HANDLE,
) {
    retain_event(device, fence, value, Some(event), None, None);
}

/// Keeps the device alive for issued work without an autonomous retirement
/// registration. A value of `u64::MAX` represents a missing completion fence.
pub(super) fn retain_quarantined_owner(
    device: &Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    event: Option<HANDLE>,
) {
    retain_event(device, fence, value, event, Some(device.clone()), None);
}

pub(super) fn retain_quarantined_pageable(
    device: &Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    event: Option<HANDLE>,
    pageable: windows::Win32::Graphics::Direct3D12::ID3D12Pageable,
) {
    retain_event(
        device,
        fence,
        value,
        event,
        Some(device.clone()),
        Some(pageable),
    );
}

fn retain_event(
    device: &Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    event: Option<HANDLE>,
    owner: Option<Dx12Device>,
    pageable: Option<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>,
) {
    // SAFETY: the caller transfers exclusive event ownership and the cloned
    // fence is valid for this read-only completion query.
    let completed = unsafe { fence.GetCompletedValue() };
    if matches!(fence_progress(completed, value), Ok(false))
        || (owner.is_some() && completed == u64::MAX)
    {
        device
            .0
            .abandoned_fence_events
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(AbandonedFenceEvent {
                value,
                fence,
                event,
                owner,
                _pageable: pageable,
            });
    } else {
        // SAFETY: completion/loss means this event will not be observed by a
        // threadpool wait; close the transferred handle exactly once.
        if let Some(event) = event {
            unsafe {
                let _ = CloseHandle(event);
            }
        }
    }
}

pub struct Dx12FenceFuture {
    device: Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    registration: Option<Registration>,
    immediate: Option<Result<(), Error>>,
}

// D3D12 fence/device interfaces are free-threaded. Registration owns the
// thread-pool wait and drains its callback before either native handle or the
// callback context can be released, so moving a pending future only changes
// which executor thread polls or drops it.
// SAFETY: D3D12 fence/device interfaces are free-threaded; registration Drop
// drains the callback before its context or HANDLE can be released.
unsafe impl Send for Dx12FenceFuture {}

impl Dx12FenceFuture {
    pub(super) fn immediate(
        device: Dx12Device,
        fence: ID3D12Fence,
        value: u64,
        result: Result<(), Error>,
    ) -> Self {
        Self {
            device,
            fence,
            value,
            registration: None,
            immediate: Some(result),
        }
    }

    pub(super) fn new(device: Dx12Device, fence: ID3D12Fence, value: u64) -> Self {
        Self::register(device, fence, value, None)
    }

    pub(super) fn with_timeout(
        device: Dx12Device,
        fence: ID3D12Fence,
        value: u64,
        timeout: Duration,
    ) -> Self {
        let Ok(ticks) = i64::try_from(timeout.as_nanos().div_ceil(100)) else {
            return Self::immediate(device, fence, value, Err(Error::InvalidRange));
        };
        // A negative FILETIME specifies a relative interval in 100 ns units.
        let relative = (-ticks) as u64;
        let timeout = FILETIME {
            dwLowDateTime: relative as u32,
            dwHighDateTime: (relative >> 32) as u32,
        };
        Self::register(device, fence, value, Some(timeout))
    }

    fn register(
        device: Dx12Device,
        fence: ID3D12Fence,
        value: u64,
        timeout: Option<FILETIME>,
    ) -> Self {
        // SAFETY: this future owns a cloned fence COM interface; querying it
        // is side-effect free and `fence_progress` handles device removal.
        let completed = unsafe { fence.GetCompletedValue() };
        match fence_progress(completed, value) {
            Err(error) => return Self::immediate(device, fence, value, Err(error)),
            Ok(true) => return Self::immediate(device, fence, value, Ok(())),
            Ok(false) => {}
        }
        if timeout.is_some_and(|time| time.dwLowDateTime == 0 && time.dwHighDateTime == 0) {
            return Self::immediate(device, fence, value, Err(Error::Timeout));
        }
        // SAFETY: no borrowed pointers are supplied; the returned event HANDLE
        // is owned by this future/registration on every success path.
        let event = match unsafe { CreateEventW(None, false, false, None) } {
            Ok(event) => event,
            Err(error) => {
                return Self::immediate(device, fence, value, Err(native_error(error)));
            }
        };
        let state = Arc::new(WakeState {
            wait_result: AtomicU32::new(WAIT_PENDING),
            waker: Mutex::new(None),
        });
        let context = Arc::into_raw(state.clone());
        // SAFETY: `context` was produced by Arc::into_raw and remains owned by
        // Registration until callback drain; callback ABI matches wake_on_fence.
        let wait = match unsafe {
            CreateThreadpoolWait(Some(wake_on_fence), Some(context.cast_mut().cast()), None)
        } {
            Ok(wait) => wait,
            Err(error) => {
                // SAFETY: threadpool wait was not created, so this path solely
                // recovers the raw Arc once and closes the still-owned event.
                unsafe {
                    drop(Arc::from_raw(context));
                    let _ = CloseHandle(event);
                }
                return Self::immediate(device, fence, value, Err(native_error(error)));
            }
        };
        let registration = Registration {
            wait,
            event: Some(event),
            context,
            state,
        };
        // SAFETY: Registration owns wait/event and callback context; Windows
        // borrows the event until registration Drop cancels and drains the wait.
        // The optional timeout is read by the call when it arms the wait.
        unsafe { SetThreadpoolWait(wait, Some(event), timeout.as_ref().map(std::ptr::from_ref)) };
        // SAFETY: fence is retained by this future and event lifetime is
        // extended by either the registration or abandoned-event device store.
        match unsafe { fence.SetEventOnCompletion(value, event) } {
            Ok(()) => Self {
                device,
                fence,
                value,
                registration: Some(registration),
                immediate: None,
            },
            Err(error) => Self::immediate(device, fence, value, Err(native_error(error))),
        }
    }
}

impl Drop for Dx12FenceFuture {
    fn drop(&mut self) {
        let mut registration = self.registration.take();
        let event = registration.as_mut().and_then(|entry| entry.event.take());
        // Close the threadpool wait before any path is allowed to close the
        // event, including a concurrent retire pass.
        drop(registration);
        if let Some(event) = event {
            retain_abandoned_event(&self.device, self.fence.clone(), self.value, event);
        }
        retire(&self.device);
    }
}

impl Future for Dx12FenceFuture {
    type Output = Result<(), Error>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if let Some(result) = &this.immediate {
            if result.is_ok() {
                retire(&this.device);
            }
            return Poll::Ready(result.clone());
        }
        // SAFETY: `this` owns a cloned fence COM interface and this read has no
        // queue-side effect.
        let completed = unsafe { this.fence.GetCompletedValue() };
        match fence_progress(completed, this.value) {
            Err(error) => return Poll::Ready(Err(error)),
            Ok(true) => {
                retire(&this.device);
                return Poll::Ready(Ok(()));
            }
            Ok(false) => {}
        }
        let registration = this
            .registration
            .as_ref()
            .expect("pending fence has a wait");
        *registration
            .state
            .waker
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(context.waker().clone());
        let wait_result = registration.state.wait_result.load(Ordering::Acquire);
        if wait_result != WAIT_PENDING {
            // SAFETY: as above, the future retains the fence for this poll.
            let completed = unsafe { this.fence.GetCompletedValue() };
            if !fence_progress(completed, this.value)? {
                if wait_result == WAIT_TIMEOUT.0 {
                    return Poll::Ready(Err(Error::Timeout));
                }
                return Poll::Ready(Err(Error::Backend(
                    "DX12 fence event signaled before the target value".into(),
                )));
            }
            retire(&this.device);
            return Poll::Ready(Ok(()));
        }
        Poll::Pending
    }
}

#[cfg(test)]
#[path = "../../tests/backend/encoder/fence_wait.rs"]
mod tests;
