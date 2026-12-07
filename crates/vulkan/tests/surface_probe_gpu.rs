//! Checks temporary Win32 WSI probing before creating a Vulkan device.
#![cfg(all(windows, feature = "hardware-tests"))]

#[path = "support/mod.rs"]
mod support;

use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::{Vulkan, VulkanInstance};
use raw_window_handle::{DisplayHandle, RawWindowHandle, Win32WindowHandle, WindowHandle};
use std::{num::NonZeroIsize, sync::Arc};
use support::block;

#[link(name = "user32")]
unsafe extern "system" {
    fn CreateWindowExW(
        extended_style: u32,
        class: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: isize,
        menu: isize,
        instance: isize,
        parameter: *const (),
    ) -> isize;
    fn DestroyWindow(window: isize) -> i32;
}

struct HiddenWindow(NonZeroIsize);

impl HiddenWindow {
    fn new() -> Self {
        const WS_POPUP: u32 = 0x8000_0000;
        const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
        const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
        let class: Vec<_> = "STATIC\0".encode_utf16().collect();
        // SAFETY: STATIC is a system class. The window remains hidden and is
        // destroyed by its owner on the creating thread.
        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                class.as_ptr(),
                std::ptr::null(),
                WS_POPUP,
                0,
                0,
                96,
                64,
                0,
                0,
                0,
                std::ptr::null(),
            )
        };
        Self(NonZeroIsize::new(hwnd).expect("hidden WSI window"))
    }

    fn handle(&self) -> WindowHandle<'_> {
        let raw = RawWindowHandle::Win32(Win32WindowHandle::new(self.0));
        // SAFETY: the owned HWND remains live while its handle is borrowed.
        unsafe { WindowHandle::borrow_raw(raw) }
    }
}

impl Drop for HiddenWindow {
    fn drop(&mut self) {
        // SAFETY: this is the owning thread and all WSI objects have been dropped.
        unsafe { DestroyWindow(self.0.get()) };
    }
}

#[test]
fn probes_before_open_and_revalidates_the_live_window() {
    let first = VulkanInstance::new().unwrap().instance().unwrap();
    let foreign = VulkanInstance::new().unwrap().instance().unwrap();
    let adapters = first.enumerate().unwrap();
    let foreign_adapter = foreign.enumerate().unwrap().remove(0);
    let window = HiddenWindow::new();
    let target = (window.handle(), DisplayHandle::windows());

    assert_eq!(
        first.probe_surface(foreign_adapter.id, target),
        Err(Error::WrongDevice)
    );
    let nonexistent = AdapterId {
        ordinal: u64::MAX,
        ..adapters[0].id
    };
    assert_eq!(
        first.probe_surface(nonexistent, target),
        Err(Error::Unsupported("the requested Vulkan adapter"))
    );
    let adapter = adapters
        .into_iter()
        .find(|adapter| {
            let support = first.probe_surface(adapter.id, target).unwrap();
            eprintln!("Vulkan WSI probe on {}: {support:?}", adapter.name);
            support == SurfaceCompatibility::Compatible
        })
        .expect("presentation-capable adapter");
    assert_eq!(
        first.probe_surface(adapter.id, target).unwrap(),
        SurfaceCompatibility::Compatible
    );

    let device = block(first.open(DeviceRequest {
        adapter: adapter.id,
        required_features: vec![],
    }))
    .unwrap();
    // SAFETY: the owned window outlives the device-bound surface and its lease.
    let mut surface = unsafe {
        Vulkan::surface_from_raw_window_handle(&device, target.0.as_raw(), target.1.as_raw())
    }
    .unwrap();
    let config = surface
        .suggest_configuration([96, 64], PresentModePreference::AutoVsync)
        .unwrap();
    block(surface.configure(&config)).unwrap();
    let image = block(surface.acquire()).unwrap();
    assert_eq!(image.extent(), config.extent);

    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    // SAFETY: this single-step plan binds an acquired image from this device.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 104_999,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Present,
                waits: vec![],
            }]),
        )
    };
    // SAFETY: the lease is exclusive and no earlier commands use it.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![BoundStep {
                step: plan.step(0),
                payload: StepPayload::Present(PresentBinding::new(image)),
            }],
            plan,
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("Vulkan probe fixture failed to present");
    };
    assert_eq!(receipt.presents.len(), 1);
    block(device.wait_completion(&receipt.checkpoints[0].point)).unwrap();
    block(device.wait_idle()).unwrap();
}
