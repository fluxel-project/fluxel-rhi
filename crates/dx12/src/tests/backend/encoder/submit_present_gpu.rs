//! Submission boundaries for a stale or uncertain DXGI Present lease.
#![cfg(feature = "hardware-tests")]

use crate::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use raw_window_handle::{RawWindowHandle, Win32WindowHandle};
use std::{num::NonZeroIsize, sync::Arc};
use windows::{
    Win32::{
        Foundation::HWND,
        UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
        },
    },
    core::w,
};

#[path = "../support.rs"]
mod support;
use support::block;

struct Window(HWND);

impl Window {
    fn new(title: windows::core::PCWSTR) -> Self {
        // SAFETY: STATIC is predefined; this fixture owns the HWND and keeps
        // it alive until the surface and every image lease are dropped.
        Self(
            unsafe {
                CreateWindowExW(
                    WINDOW_EX_STYLE(0),
                    w!("STATIC"),
                    title,
                    WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                    96,
                    96,
                    192,
                    128,
                    None,
                    None,
                    None,
                    None,
                )
            }
            .expect("create Present test window"),
        )
    }

    fn raw_handle(&self) -> RawWindowHandle {
        RawWindowHandle::Win32(Win32WindowHandle::new(
            NonZeroIsize::new(self.0.0 as isize).expect("non-null fixture HWND"),
        ))
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: this fixture owns the HWND after all surface leases drop.
        unsafe { DestroyWindow(self.0) }.expect("destroy Present test window");
    }
}

fn configured_surface(device: &Device<Dx12>, window: &Window) -> Surface<Dx12> {
    // SAFETY: `window` remains live through this returned surface's use.
    let mut surface = unsafe { Dx12::surface_from_raw_window_handle(device, window.raw_handle()) }
        .expect("create DX12 surface");
    block(surface.configure(&surface_config())).expect("configure FIFO surface");
    surface
}

fn surface_config() -> SurfaceConfig {
    SurfaceConfig {
        extent: [128, 96],
        format: TextureFormat::Rgba8Unorm,
        present_mode: PresentMode::Fifo,
        alpha_mode: CompositeAlphaMode::Opaque,
        color_space: ColorSpace::Srgb,
        usage: SurfaceUsage::RENDER_ATTACHMENT,
        maximum_frame_latency: 2,
    }
}

fn packet(
    device: &Device<Dx12>,
    image: SurfaceImage<Dx12>,
    ordinal: u64,
) -> (
    SubmissionPlan<Dx12>,
    PresentBinding<Dx12>,
    RecordedWork<Dx12>,
) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id;
    let id = PlanId {
        device: device.id(),
        ordinal,
    };
    // SAFETY: both slots use the same direct lane and the Present slot
    // explicitly depends on the preceding command slot.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([
                StepDesc {
                    lane,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
                StepDesc {
                    lane,
                    kind: StepKind::Present,
                    waits: vec![StepWait {
                        previous: StepId { plan: id, index: 0 },
                        destination: AccessScope {
                            stages: StageMask::COLOR_OUTPUT,
                            accesses: AccessMask::COLOR_WRITE,
                        },
                    }],
                },
            ]),
        )
    };
    let work = device.encoder(lane).unwrap().finish().unwrap();
    (plan, PresentBinding::new(image), work)
}

fn submit(
    device: &Device<Dx12>,
    plan: SubmissionPlan<Dx12>,
    binding: PresentBinding<Dx12>,
    work: RecordedWork<Dx12>,
    completion: CompletionRequest,
) -> SubmitOutcome<Dx12> {
    // SAFETY: the fixture owns the surface image and recorded work, and the
    // plan supplies the sole same-lane dependency required for Present.
    unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![
                BoundStep {
                    step: plan.step(0),
                    payload: StepPayload::Commands(vec![work]),
                },
                BoundStep {
                    step: plan.step(1),
                    payload: StepPayload::Present(binding),
                },
            ],
            plan,
            completion,
        })
    }
}

#[test]
fn stale_present_lease_stops_after_validated_command_prefix() {
    let window = Window::new(w!("Fluxel stale Present admission"));
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let mut surface = configured_surface(&device, &window);
    let image = block(surface.acquire()).expect("acquire test image");
    let stale_generation = image.generation();
    let (plan, binding, work) = packet(&device, image, 960_100);
    let command_step = plan.step(0);
    let _stale_after_validation = super::super::inject_pre_admission(|step| {
        let StepPayload::Present(binding) = &step.payload else {
            return;
        };
        // SAFETY: this backend-only hook borrows the lease during submission
        // to model a native generation change after Core validates the packet.
        let native = unsafe { binding.image().native_ref() };
        crate::backend::surface::submit_test_hook::invalidate_for_submit(native);
    });

    let outcome = submit(&device, plan, binding, work, CompletionRequest::End);
    let SubmitOutcome::PartiallyAccepted {
        error,
        accepted,
        tail,
    } = outcome
    else {
        panic!("stale Present must cleanly stop after its command prefix")
    };
    assert_eq!(error, Error::SurfaceOutdated);
    assert_eq!(accepted.accepted, vec![command_step]);
    assert!(accepted.presents.is_empty());
    let point = accepted
        .checkpoints
        .first()
        .expect("command checkpoint")
        .point
        .clone();
    assert_eq!(tail.next_step, 1);
    assert_eq!(tail.pending.len(), 1);
    drop(tail);
    block(device.wait_completion(&point)).expect("command prefix completion");
    assert!(matches!(block(surface.acquire()), Err(Error::SurfaceOutdated)));
    block(surface.configure(&surface_config())).expect("reconfigure stale surface generation");
    let replacement = block(surface.acquire()).expect("fresh acquire after stale generation");
    assert_ne!(replacement.generation(), stale_generation);
    drop(replacement);
    println!(
        "stale Present stopped after Core-valid command prefix without native Present handoff"
    );
}

#[test]
fn present_handoff_failure_is_indeterminate_after_native_present() {
    let window = Window::new(w!("Fluxel Present handoff uncertainty"));
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let mut surface = configured_surface(&device, &window);
    let image = block(surface.acquire()).expect("acquire test image");
    let (plan, binding, work) = packet(&device, image, 960_101);
    let command_step = plan.step(0);
    let command_lane = plan.steps()[0].lane;
    let present_step = plan.step(1);
    let present_lane = plan.steps()[1].lane;
    let _failure =
        super::super::inject_post_native_handoff(super::super::PostNativeHandoff::Present);

    let outcome = submit(
        &device,
        plan,
        binding,
        work,
        CompletionRequest::Steps(Arc::from([command_step])),
    );
    let SubmitOutcome::Indeterminate { error, uncertain } = outcome else {
        panic!("post-Present injected failure must be indeterminate")
    };
    assert!(matches!(error, Error::Backend(message) if message.contains("Present")));
    assert_eq!(uncertain.device, device.id());
    assert_eq!(uncertain.native.plan, present_step.plan);
    assert_eq!(
        uncertain.native.operation,
        super::super::Dx12SubmissionOperation::Present
    );
    assert_eq!(uncertain.native.step, Some(present_step));
    assert_eq!(uncertain.native.lane, present_lane);
    assert_eq!(uncertain.native.issued_steps, vec![command_step]);
    assert_eq!(uncertain.native.checkpoints.len(), 1);
    let checkpoint = uncertain
        .native
        .checkpoints
        .first()
        .expect("requested command checkpoint")
        .point
        .clone();
    assert_eq!(checkpoint.device(), device.id());
    assert_eq!(
        uncertain.native.checkpoints[0].covers.lane_frontiers,
        vec![(command_lane, command_step)]
    );
    block(device.wait_completion(&checkpoint)).expect("known command prefix completion");
    drop(uncertain);
    block(device.wait_idle()).expect("drain Present handoff fixture");
    let replacement = block(surface.acquire()).expect("handed Present releases surface lease");
    drop(replacement);
    println!("post-Present native handoff failure returned structured uncertainty");
}
