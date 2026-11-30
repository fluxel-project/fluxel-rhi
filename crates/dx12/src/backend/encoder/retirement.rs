//! Autonomous native-fence retirement for submitted DX12 owners.
//!
//! A completed submission must release retained command work even when its
//! caller drops every public `Device` and completion receipt.  The one-shot
//! Windows thread-pool wait owns the only extra `Dx12Device` reference; it is
//! never stored back in the device, avoiding a State -> work -> State cycle.

use std::{
    ffi::c_void,
    sync::{
        Arc,
        atomic::{AtomicIsize, Ordering},
    },
};

use fluxel_rhi_core::api::{Error, Result};

use windows::Win32::{
    Foundation::{CloseHandle, HANDLE},
    Graphics::Direct3D12::{ID3D12Fence, ID3D12Pageable},
    System::Threading::{
        CloseThreadpoolWait, CreateEventW, CreateThreadpoolWait,
        DisassociateCurrentThreadFromCallback, PTP_CALLBACK_INSTANCE, PTP_WAIT, SetThreadpoolWait,
    },
};

use super::{Dx12Device, native_error, submit::retire};

#[cfg(test)]
#[path = "../../tests/backend/encoder/retirement_test_hooks.rs"]
mod test_support;
#[cfg(all(test, feature = "hardware-tests"))]
use test_support::inject_failure;
#[cfg(test)]
use test_support::{FailureStage, fail_here};

#[cfg(test)]
pub(super) fn fail_late_direct_signal(ordinal: u32) -> bool {
    test_support::fail_direct_signal(ordinal)
}

#[cfg(all(test, feature = "hardware-tests"))]
pub(super) fn inject_late_direct_signal_failure_after(signals: u8) {
    test_support::inject_direct_signal_failure_after(signals)
}

struct RetirementContext {
    device: Dx12Device,
    event: Option<HANDLE>,
    wait: AtomicIsize,
    residency: Option<(ID3D12Fence, u64, ID3D12Pageable)>,
}

impl RetirementContext {
    fn quarantine(&mut self, fence: ID3D12Fence, value: u64) {
        let pageable = self.residency.take().map(|(_, _, pageable)| pageable);
        quarantine(&self.device, fence, value, self.event.take(), pageable);
    }
}

impl Drop for RetirementContext {
    fn drop(&mut self) {
        if let Some(event) = self.event.take() {
            // SAFETY: this context exclusively owns the event unless setup
            // transferred it to the abandoned-event store.
            unsafe {
                let _ = CloseHandle(event);
            }
        }
    }
}

unsafe extern "system" fn retire_on_fence(
    callback: PTP_CALLBACK_INSTANCE,
    context: *mut c_void,
    _: PTP_WAIT,
    _: u32,
) {
    // The raw Arc is transferred exactly once to this one-shot callback. Its
    // strong device reference retains all native state until retirement.
    let mut context = unsafe { Arc::from_raw(context.cast::<RetirementContext>()) };
    let wait = PTP_WAIT(context.wait.load(Ordering::Acquire));
    debug_assert_ne!(wait.0, 0);
    // Never drain this wait from its own callback: WaitForThreadpoolWaitCallbacks
    // would deadlock. Disassociation permits teardown without waiting on self.
    unsafe {
        DisassociateCurrentThreadFromCallback(callback);
        SetThreadpoolWait(wait, None, None);
        CloseThreadpoolWait(wait);
    }
    let owned = Arc::get_mut(&mut context).expect("one retirement context owner");
    if let Some((fence, value, pageable)) = owned.residency.take() {
        if completed(&fence, value) != Some(true) {
            quarantine(
                &owned.device,
                fence,
                value,
                owned.event.take(),
                Some(pageable),
            );
        }
    } else {
        retire(&context.device);
    }
    // Dropping context releases its final registration-owned Device Arc.
}

fn completed(fence: &ID3D12Fence, value: u64) -> Option<bool> {
    // SAFETY: the registration owns a cloned device fence; querying is pure.
    match unsafe { fence.GetCompletedValue() } {
        u64::MAX => None,
        completed => Some(completed >= value),
    }
}

/// Unwinds an unarmed wait after D3D12 rejected its event registration.
///
/// The native submission has already happened, so the fence/event is retained
/// with a recovery-only device owner rather than abandoning its in-flight
/// work. No callback can race this path because `SetThreadpoolWait` has not
/// run.
fn failed_setup(
    fence: ID3D12Fence,
    value: u64,
    raw: *const RetirementContext,
    wait: PTP_WAIT,
    error: Error,
) -> Result<()> {
    // SAFETY: this is the sole raw-Arc owner while the wait is unarmed.
    unsafe {
        CloseThreadpoolWait(wait);
        let mut context = Arc::from_raw(raw);
        Arc::get_mut(&mut context)
            .expect("unarmed retirement context has one owner")
            .quarantine(fence, value);
    }
    Err(error)
}

fn quarantine(
    device: &Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    event: Option<HANDLE>,
    pageable: Option<ID3D12Pageable>,
) {
    if let Some(pageable) = pageable {
        super::fence_wait::retain_quarantined_pageable(device, fence, value, event, pageable);
    } else {
        super::fence_wait::retain_quarantined_owner(device, fence, value, event);
    }
}

/// Registers one terminal lane fence without CPU polling or a user worker.
///
/// A registration failure leaves the existing in-flight owner intact rather
/// than claiming completion. Device removal (`u64::MAX`) remains quarantined.
pub(super) fn register(device: &Dx12Device, ordinal: u32, value: u64) -> Result<()> {
    if value == u64::MAX {
        return Ok(());
    }
    let fence = super::super::queue::fence(device, ordinal)?.clone();
    register_fence(device, fence, value, None)
}

/// Retains an accepted residency operation independently of its host receipt.
pub(in crate::backend) fn register_residency(
    device: &Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    pageable: ID3D12Pageable,
) {
    // Native enqueue already succeeded. Host completion remains observable
    // even when autonomous registration had to retain the pageable in quarantine.
    let _ = register_fence(device, fence, value, Some(pageable));
}

fn register_fence(
    device: &Dx12Device,
    fence: ID3D12Fence,
    value: u64,
    pageable: Option<ID3D12Pageable>,
) -> Result<()> {
    #[cfg(not(all(test, feature = "hardware-tests")))]
    let force_residency_setup = false;
    // EnqueueMakeResident may finish before registration starts. Exercise the
    // injected setup failures after native acceptance even on fast adapters.
    #[cfg(all(test, feature = "hardware-tests"))]
    let force_residency_setup = pageable.is_some() && test_support::registration_failure_is_armed();
    match completed(&fence, value) {
        Some(true) if !force_residency_setup => {
            if pageable.is_none() {
                retire(device);
            }
            return Ok(());
        }
        None => {
            // Native handoff already happened. A sparse-only packet need not
            // own an encoder/device Arc, so loss also requires the error-only
            // owner quarantine before reporting uncertainty.
            quarantine(device, fence, value, None, pageable);
            return Err(Error::DeviceLost);
        }
        Some(_) => {}
    }
    // SAFETY: the event is newly created, nonsignaled, and owned until the
    // callback closes it or registration setup unwinds it.
    #[cfg(test)]
    if fail_here(FailureStage::Event) {
        quarantine(device, fence, value, None, pageable);
        return Err(Error::Backend("injected CreateEventW failure".into()));
    }
    let event = match unsafe { CreateEventW(None, false, false, None) } {
        Ok(event) => event,
        Err(error) => {
            quarantine(device, fence, value, None, pageable);
            return Err(native_error(error));
        }
    };
    let context = Arc::new(RetirementContext {
        device: device.clone(),
        event: Some(event),
        wait: AtomicIsize::new(0),
        residency: pageable.map(|pageable| (fence.clone(), value, pageable)),
    });
    let raw = Arc::into_raw(context);
    // SAFETY: `raw` remains owned by this setup path until it is transferred to
    // the callback; the callback ABI matches retire_on_fence.
    #[cfg(test)]
    if fail_here(FailureStage::Wait) {
        // SAFETY: this setup path still exclusively owns the raw Arc.
        let mut context = unsafe { Arc::from_raw(raw) };
        Arc::get_mut(&mut context)
            .expect("unarmed retirement context has one owner")
            .quarantine(fence, value);
        return Err(Error::Backend(
            "injected CreateThreadpoolWait failure".into(),
        ));
    }
    let wait = match unsafe {
        CreateThreadpoolWait(Some(retire_on_fence), Some(raw.cast_mut().cast()), None)
    } {
        Ok(wait) => wait,
        Err(error) => {
            // SAFETY: no wait was created, so this setup path exclusively
            // owns the raw Arc and can transfer its event to quarantine.
            let mut context = unsafe { Arc::from_raw(raw) };
            Arc::get_mut(&mut context)
                .expect("unarmed retirement context has one owner")
                .quarantine(fence, value);
            return Err(native_error(error));
        }
    };
    // The wait is intentionally not armed yet. D3D12 owns the event
    // registration first, so a SetEventOnCompletion failure has no callback
    // race and can transfer the event to device-owned retirement safely.
    unsafe { (*raw).wait.store(wait.0, Ordering::Release) };
    #[cfg(test)]
    if fail_here(FailureStage::SetEvent) {
        return failed_setup(
            fence,
            value,
            raw,
            wait,
            Error::Backend("injected SetEventOnCompletion failure".into()),
        );
    }
    if let Err(error) = unsafe { fence.SetEventOnCompletion(value, event) } {
        return failed_setup(fence, value, raw, wait, native_error(error));
    }
    // SAFETY: the native fence now owns event signaling. If it already
    // completed, arming observes the signaled event and the callback owns
    // context teardown; setup touches no context after this call.
    unsafe { SetThreadpoolWait(wait, Some(event), None) };
    Ok(())
}

#[cfg(all(test, feature = "hardware-tests"))]
#[path = "../../tests/backend/encoder/retirement.rs"]
mod hardware_tests;

#[cfg(all(test, feature = "hardware-tests"))]
#[path = "../../tests/backend/encoder/residency_retirement_gpu.rs"]
mod residency_tests;

#[cfg(all(test, feature = "hardware-tests"))]
#[path = "../../tests/backend/encoder/committed_residency_retirement_gpu.rs"]
mod committed_residency_tests;
